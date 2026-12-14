"""ET for DiT (official DiT `models.py`: blocks[i].attn is a timm Attention, no prefix token).

Layers are calibrated sequentially: layer m is fitted on the attention inputs modulate(norm1(h), shift, scale) of
the partially converted model (layers < m already ET) against the teacher output on the teacher's input.

Optional LoRA recovery (train_lora) follows the DiT training recipe: diffusion loss of DiT (epsilon MSE + VLB),
uniform timesteps, 10% class-label dropout (DiT's training mode), ADM center crop + horizontal flip, sd-vae-ft-mse
posterior samples x 0.18215, AdamW (lr 1e-4 constant, weight decay 0), global batch 256 accumulated over
micro-batches of 16, BF16 autocast forward on CUDA, no EMA. Rank-8 LoRA on attn.qkv (one pair each for q, k, v),
the attention output projection, mlp.fc1 and mlp.fc2 of every block, plus the new ET tensors.

Sampling (sample_groups) follows the DiT5 protocol: 250-step DDPM, classifier-free guidance 1.5 on the first three
latent channels, labels balanced over the 1,000 classes, groups of 16 images with one generator per group.
"""
import json
import math
import random
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler

from .attention import ETViTAttention
from .convert import convert, load_et_state
from .lora import add_lora, lora_optimizer, lora_state, save_recovered

LATENT_SCALE = 0.18215
NULL_LABEL = 1000
HOLDOUT_SEED = 20260927      # per-class shuffle that holds out one ImageNet training image per class
DRAW_STRIDE = 1000003        # augmentation seed of a draw = seed + DRAW_STRIDE * draw
LORA_SEED_OFFSET = 991       # LoRA factors: CPU generator seeded with seed + 991
TRAIN_SEED_OFFSET = 1729     # global RNG at the first update: seed + 1729
LOADER_SEED_OFFSET = 817


def _sites(model, kernel, shared, rule, impl):
    teacher = [blk.attn for blk in model.blocks]
    make = lambda i, attn: ETViTAttention(attn, kernel, shared, 0, rule, impl)
    install = lambda i, et: setattr(model.blocks[i], 'attn', teacher[i] if et is None else et)
    return teacher, make, install


@torch.no_grad()
def convert_dit(model, samples, kernel=7, shared=32, rule='global', rounds=2, sequential=True, impl='dense',
                mb=32, log=print):
    """samples: list of dicts with x (noisy latents [b, 4, 32, 32]), t (timesteps [b]), y (labels [b], 1000 = null)."""
    model.eval()
    teacher, make, install = _sites(model, kernel, shared, rule, impl)
    run = lambda s: model(s['x'], s['t'], s['y'])
    return convert(teacher, make, install, run, samples, sequential=sequential, rounds=rounds, mb=mb, log=log)


def load_et_dit(model, state, kernel=7, shared=32, rule='global', impl='sparse'):
    teacher, make, install = _sites(model, kernel, shared, rule, impl)
    for i, attn in enumerate(teacher):
        install(i, make(i, attn))
    return load_et_state(model, state)


# ----------------------------------------------------------------------------------------------- LoRA recovery
def add_lora_dit(model, rank=8, seed=LORA_SEED_OFFSET):
    """Rank-r LoRA on qkv (3 chunks), the output projection, fc1 and fc2 of every block (in this order), for a
    converted model (ET layers) or the softmax teacher. Returns the trainable tensor names."""
    targets = []
    for blk in model.blocks:
        out = 'out_proj' if isinstance(blk.attn, ETViTAttention) else 'proj'
        targets += [(blk.attn, 'qkv', 3), (blk.attn, out, 1), (blk.mlp, 'fc1', 1), (blk.mlp, 'fc2', 1)]
    return add_lora(model, targets, rank, seed)


def imagenet_train_records(root):
    """(path, label) of the ImageNet training images in the training order.

    Classes are the sorted subdirectories of `root`; inside class `label` the sorted *.JPEG files are shuffled with
    random.Random(HOLDOUT_SEED + label) and the first one is held out (1,000 development images), so the list has
    1,280,167 images for ILSVRC-2012."""
    root = Path(root)
    records = []
    for label, wnid in enumerate(sorted(p.name for p in root.iterdir() if p.is_dir())):
        files = sorted((root / wnid).glob('*.JPEG'))
        random.Random(HOLDOUT_SEED + label).shuffle(files)
        records += [(str(p), label) for p in files[1:]]
    return records


def center_crop(image, size=256):
    """ADM center crop of the official DiT train.py (PIL in, PIL out)."""
    while min(*image.size) >= 2 * size:
        image = image.resize(tuple(x // 2 for x in image.size), resample=Image.BOX)
    scale = size / min(*image.size)
    image = image.resize(tuple(round(x * scale) for x in image.size), resample=Image.BICUBIC)
    arr = np.array(image)
    y, x = (arr.shape[0] - size) // 2, (arr.shape[1] - size) // 2
    return Image.fromarray(arr[y:y + size, x:x + size])


@contextmanager
def augmentation_rng(seed):
    """Seed python / numpy / torch for one sample and restore the global state afterwards."""
    saved = random.getstate(), np.random.get_state(), torch.get_rng_state()
    random.seed(seed); np.random.seed(seed % 2 ** 32)
    torch.random.default_generator.manual_seed(seed)
    try:
        yield
    finally:
        random.setstate(saved[0]); np.random.set_state(saved[1]); torch.set_rng_state(saved[2])


class TrainImages(Dataset):
    """Training images indexed by (index, draw): ADM center crop, random horizontal flip, [-1, 1]. The flip of a
    draw is fixed by seed + DRAW_STRIDE * draw."""

    def __init__(self, records, seed=0, image_size=256):
        from torchvision import transforms
        self.records, self.seed = records, seed
        self.transform = transforms.Compose([
            transforms.Lambda(lambda im: center_crop(im, image_size)), transforms.RandomHorizontalFlip(),
            transforms.ToTensor(), transforms.Normalize([.5] * 3, [.5] * 3, inplace=True)])

    def __len__(self):
        return len(self.records)

    def __getitem__(self, key):
        index, draw = key
        path, label = self.records[index]
        with augmentation_rng(self.seed + DRAW_STRIDE * draw):
            with Image.open(path) as im:
                image = self.transform(im.convert('RGB'))
        return image, label


class EpochBatches(Sampler):
    """One shuffled pass without replacement (randperm with `seed`), last partial batch kept; yields
    [(index, draw)] for the updates start..stop-1, draw = position in the permutation."""

    def __init__(self, length, batch, start, stop, seed=0):
        if stop > math.ceil(length / batch):
            raise ValueError(f'{stop} updates exceed one pass over {length} images')
        self.length, self.batch, self.start, self.stop, self.seed = length, batch, start, stop, seed

    def __iter__(self):
        order = torch.randperm(self.length, generator=torch.Generator().manual_seed(self.seed))
        for step in range(self.start, self.stop):
            yield [(int(order[j]), j) for j in range(step * self.batch, min((step + 1) * self.batch, self.length))]

    def __len__(self):
        return self.stop - self.start


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def set_rng_state(s):
    random.setstate(s['python']); np.random.set_state(s['numpy']); torch.set_rng_state(s['torch'].cpu())
    if s['cuda']:
        torch.cuda.set_rng_state_all([x.cpu() for x in s['cuda']])


def lora_step(model, diffusion, opt, params, z, y, t, microbatch, autocast=False):
    """One update on a global batch: DiT diffusion loss averaged over the batch, accumulated over micro-batches."""
    def pred(x, tt, **kw):
        with torch.autocast('cuda', dtype=torch.bfloat16) if autocast else nullcontext():
            return model(x, tt, **kw).float()

    opt.zero_grad(set_to_none=True)
    total = 0.
    for lo in range(0, len(z), microbatch):
        sl = slice(lo, lo + microbatch)
        loss = diffusion.training_losses(pred, z[sl], t[sl], dict(y=y[sl]))['loss'].mean() * len(z[sl]) / len(z)
        if not torch.isfinite(loss):
            raise FloatingPointError('non-finite diffusion loss')
        loss.backward()
        total += float(loss.detach())
    if any(p.grad is None or not torch.isfinite(p.grad).all() for p in params):
        raise FloatingPointError('missing or non-finite gradient')
    opt.step()
    return total


def train_lora(model, vae_encode, diffusion, dataset, out_dir, steps=1000, batch=256, microbatch=16, lr=1e-4,
               seed=0, milestones=(250, 1000), save_every=50, workers=3, device='cuda', autocast=True, log=print):
    """LoRA recovery of a DiT prepared with add_lora_dit (model in train mode on `device`).

    vae_encode(images) -> latents (posterior sample x LATENT_SCALE); diffusion = DiT's create_diffusion(''). Writes
    <out_dir>/step-<step>/{lora,et_state}.safetensors (et.lora.save_recovered) at every milestone and keeps a rolling
    <out_dir>/checkpoint-latest.pt to resume from. Returns the last completed update."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = lora_optimizer(model, lr)
    ck = out_dir / 'checkpoint-latest.pt'
    seed_all(seed + TRAIN_SEED_OFFSET)
    step = 0
    if ck.exists():
        st = torch.load(ck, map_location='cpu', weights_only=False)
        own = dict(model.named_parameters())
        with torch.no_grad():
            for n, v in st['model'].items():
                own[n].copy_(v)
        opt.load_state_dict(st['optimizer']); set_rng_state(st['rng']); step = st['step']
        log(json.dumps(dict(resumed_at=step)))

    def save():
        tmp = Path(str(ck) + '.tmp')
        torch.save(dict(model=lora_state(model), optimizer=opt.state_dict(), rng=rng_state(), step=step), tmp)
        tmp.replace(ck)

    if step >= steps:
        return step
    loader = DataLoader(dataset, batch_sampler=EpochBatches(len(dataset), batch, step, steps, seed),
                        num_workers=workers, pin_memory=device == 'cuda',
                        generator=torch.Generator().manual_seed(seed + LOADER_SEED_OFFSET))
    for images, labels in loader:
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        with torch.no_grad():
            z = torch.cat([vae_encode(x) for x in images.split(microbatch)])
        t = torch.randint(0, diffusion.num_timesteps, (len(z),), device=device)
        loss = lora_step(model, diffusion, opt, params, z, labels, t, microbatch, autocast and device == 'cuda')
        step += 1
        if step % 25 == 0 or step in (1, 2):
            log(json.dumps(dict(step=step, loss=round(loss, 6))))
        if step % save_every == 0 or step in milestones or step == steps:
            save()
        if step in milestones or step == steps:
            save_recovered(model, out_dir / f'step-{step:07d}')
    return step


# ----------------------------------------------------------------------------------------------- sampling (FID)
def balanced_labels(samples, seed):
    """samples / 1000 copies of every class, permuted with `seed`."""
    if samples % 1000:
        raise ValueError('balanced labels need a multiple of 1000 samples')
    return np.random.default_rng(seed).permutation(np.tile(np.arange(1000, dtype=np.int64), samples // 1000))


def group_layout(samples, group_size=16, sample_seed=9301431, label_seed=9301432):
    """Groups of `group_size` images; group i uses the generator seed sample_seed + i."""
    labels = balanced_labels(samples, label_seed)
    return [dict(index=i, start=s, count=min(group_size, samples - s), seed=sample_seed + i,
                 labels=labels[s:s + group_size].tolist()) for i, s in enumerate(range(0, samples, group_size))]


@torch.no_grad()
def sample_groups(model, diffusion, groups, device, cfg_scale=1.5, latent=32, state_path=None, checkpoint_every=10,
                  log=print):
    """Ancestral DDPM sampling with classifier-free guidance (DiT forward_with_cfg), several groups in one batch.
    Each group has its own generator, so its initial noise and every per-step noise draw do not depend on how the
    groups are batched. Returns one latent tensor per group."""
    gens, zs, ys = [], [], []
    for gr in groups:
        gen = torch.Generator(device=device).manual_seed(gr['seed'])
        zs.append(torch.randn(gr['count'], 4, latent, latent, generator=gen, device=device))
        ys.append(torch.as_tensor(gr['labels'], device=device)); gens.append(gen)
    counts = [gr['count'] for gr in groups]
    total = sum(counts)
    yall = torch.cat(ys)
    y2 = torch.cat([yall, torch.full_like(yall, NULL_LABEL)])
    img = torch.cat([torch.cat(zs)] * 2)
    steps = list(range(diffusion.num_timesteps))[::-1]
    start = 0
    if state_path is not None and Path(state_path).exists():
        st = torch.load(state_path, map_location='cpu', weights_only=False)
        if st['groups'] != [gr['index'] for gr in groups]:
            raise ValueError('sampling state belongs to other groups')
        img = st['img'].to(device)
        for gen, s in zip(gens, st['gens']):
            gen.set_state(s)
        start = st['next_pos']
        log(json.dumps(dict(resumed_at_step=start)))

    def prediction(x, t, **kw):
        v = model.forward_with_cfg(x, t, **kw)
        if not torch.isfinite(v).all():
            raise FloatingPointError('non-finite prediction')
        return v

    kwargs = dict(y=y2, cfg_scale=cfg_scale)
    for pos in range(start, len(steps)):
        i = steps[pos]
        t = torch.full((2 * total,), i, dtype=torch.long, device=device)
        out = diffusion.p_mean_variance(prediction, img, t, clip_denoised=False, model_kwargs=kwargs)
        parts = [torch.randn(2 * c, 4, latent, latent, generator=gen, device=device) for gen, c in zip(gens, counts)]
        noise = torch.cat([p[:c] for p, c in zip(parts, counts)] + [p[c:] for p, c in zip(parts, counts)])
        nonzero = (t != 0).float().view(-1, 1, 1, 1)
        img = out['mean'] + nonzero * torch.exp(0.5 * out['log_variance']) * noise
        done = pos + 1
        if state_path is not None and done % checkpoint_every == 0 and done < len(steps):
            tmp = Path(str(state_path) + '.tmp')
            torch.save(dict(groups=[gr['index'] for gr in groups], img=img.cpu(), gens=[g.get_state() for g in gens],
                            next_pos=done), tmp)
            tmp.replace(state_path)
        if done % 25 == 0:
            log(json.dumps(dict(step=done, of=len(steps))))
    result = img[:total]
    if not torch.isfinite(result).all():
        raise FloatingPointError('non-finite sampled latent')
    return list(result.split(counts))


def pixel_array(decoded):
    """uint8 HWC pixels as in DiT sample_ddp.py."""
    return torch.clamp(127.5 * decoded + 128.0, 0, 255).permute(0, 2, 3, 1).to('cpu', dtype=torch.uint8).numpy()
