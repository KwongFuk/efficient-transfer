"""Class-conditional DiT-XL/2 samples for FID-50K (teacher, ET, or ET + LoRA).

250-step DDPM, classifier-free guidance 1.5, labels balanced over the 1,000 classes, sd-vae-ft-mse decoder, uint8
pixels, float32 without TF32. Images are generated in groups of 16; group i has its own generator seeded with
9301431 + i, so every image is fixed by the seeds regardless of sharding or batching, and all models see the same
noise. Each finished group is written as its own .npz, so shards can be resumed.

  # ET + LoRA (1,000 updates), 50,000 samples split over 8 processes (e.g. a job array)
  python scripts/sample_dit.py --dit-repo DiT --checkpoint DiT-XL-2-256x256.pt \
      --et-state dit_xl2/et_lora1000/et_state.safetensors --lora dit_xl2/et_lora1000/lora.safetensors \
      --num-shards 8 --shard $SLURM_ARRAY_TASK_ID --out samples/et_lora1000
  # teacher: omit --et-state; teacher + LoRA control: --lora only
  python scripts/sample_dit.py --merge --out samples/et_lora1000          # -> samples.npz (arr_0, labels)

FID / IS: the ADM evaluation suite (guided-diffusion evaluations/evaluator.py) against VIRTUAL_imagenet256_labeled.npz.
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from et.convert import read_et_state                                                          # noqa: E402
from et.dit import LATENT_SCALE, group_layout, load_et_dit, pixel_array, sample_groups          # noqa: E402
from et.lora import merge_lora                                                                 # noqa: E402


def merge(a, groups):
    out = Path(a.out)
    images, labels = [], []
    for gr in groups:
        with np.load(out / f'batch-{gr["index"]:06d}.npz') as f:
            if list(f['labels']) != gr['labels']:
                raise ValueError(f'group {gr["index"]} was sampled with other labels')
            images.append(f['arr_0']); labels.append(f['labels'])
    arr = np.concatenate(images)
    np.savez(out / 'samples.npz', arr_0=arr, labels=np.concatenate(labels))
    print(f'{out / "samples.npz"}: {arr.shape}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dit-repo'); ap.add_argument('--checkpoint')
    ap.add_argument('--model', default='DiT-XL/2'); ap.add_argument('--image-size', type=int, default=256)
    ap.add_argument('--et-state', help='et_state.safetensors / .pt (omit for the teacher)')
    ap.add_argument('--lora', help='lora.safetensors (merged into the frozen weights before sampling)')
    ap.add_argument('--kernel', type=int, default=7); ap.add_argument('--shared', type=int, default=32)
    ap.add_argument('--vae', default='stabilityai/sd-vae-ft-mse')
    ap.add_argument('--samples', type=int, default=50000); ap.add_argument('--group-size', type=int, default=16)
    ap.add_argument('--sample-seed', type=int, default=9301431); ap.add_argument('--label-seed', type=int, default=9301432)
    ap.add_argument('--cfg-scale', type=float, default=1.5); ap.add_argument('--sampling-steps', type=int, default=250)
    ap.add_argument('--groups-per-batch', type=int, default=8)
    ap.add_argument('--num-shards', type=int, default=1)
    ap.add_argument('--shard', type=int, default=int(os.environ.get('SLURM_ARRAY_TASK_ID', 0)))
    ap.add_argument('--out', required=True); ap.add_argument('--merge', action='store_true')
    a = ap.parse_args()
    groups = group_layout(a.samples, a.group_size, a.sample_seed, a.label_seed)
    if a.merge:
        return merge(a, groups)
    if not (a.dit_repo and a.checkpoint):
        ap.error('--dit-repo and --checkpoint are required for sampling')
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    sys.path.insert(0, a.dit_repo)
    from diffusers.models import AutoencoderKL
    from diffusion import create_diffusion
    from models import DiT_models

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mine = [groups[int(i)] for i in np.array_split(np.arange(len(groups)), a.num_shards)[a.shard]]
    todo = [gr for gr in mine if not (out / f'batch-{gr["index"]:06d}.npz').exists()]
    if not todo:
        print('shard complete'); return
    model = DiT_models[a.model](input_size=a.image_size // 8, num_classes=1000)
    model.load_state_dict(torch.load(a.checkpoint, map_location='cpu', weights_only=False), strict=True)
    if a.lora:
        merge_lora(model, a.lora)
    if a.et_state:
        load_et_dit(model, read_et_state(a.et_state), a.kernel, a.shared)
    model = model.cuda().eval().requires_grad_(False)
    vae = AutoencoderKL.from_pretrained(a.vae).cuda().eval()
    diffusion = create_diffusion(str(a.sampling_steps))
    for lo in range(0, len(todo), a.groups_per_batch):
        chunk = todo[lo:lo + a.groups_per_batch]
        latents = sample_groups(model, diffusion, chunk, 'cuda', a.cfg_scale, a.image_size // 8,
                                state_path=out / f'shard-{a.shard:03d}-state.pt', log=lambda s: print(s, flush=True))
        with torch.no_grad():
            for gr, lat in zip(chunk, latents):
                decoded = vae.decode(lat / LATENT_SCALE).sample
                if not torch.isfinite(decoded).all():
                    raise FloatingPointError('non-finite decoded image')
                path = out / f'batch-{gr["index"]:06d}.npz'
                tmp = path.with_name(path.name + '.tmp')
                with tmp.open('wb') as f:
                    np.savez(f, arr_0=pixel_array(decoded), labels=np.asarray(gr['labels'], dtype=np.int64))
                tmp.replace(path)
        state_file = out / f'shard-{a.shard:03d}-state.pt'
        if state_file.exists():
            state_file.unlink()
    print(f'shard {a.shard}: {len(todo)} groups written')


if __name__ == '__main__':
    main()
