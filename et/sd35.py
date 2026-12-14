"""ET for SD3.5-Medium (diffusers SD3Transformer2DModel, 24 MMDiT blocks).

Converted modules (as in T5): the image-only `attn2` of blocks 0-12 and the joint attention `attn` of blocks
19-23 (18 modules); the joint attention of blocks 0-18 stays softmax. In a joint attention the token order is
[text (p tokens), image (L tokens)]: text queries keep full softmax over all keys (the exact prefix), image queries
attend exactly to all text keys + the NAT k x k image window + s shared image keys, and the remote set / global
state run over image tokens only. attn2 is the same operator with p = 0. QKV projections, the per-head RMSNorms and
the output projections (to_out / to_add_out) are the frozen teacher modules.

Optional LoRA recovery (lora_step and helpers) uses the flow-matching objective of SD3: logit-normal timestep indices
into the shift-3 schedule of the pipeline's scheduler, x_t = (1 - sigma) z + sigma * noise, unweighted MSE to the
velocity noise - z. Rank-8 LoRA on all attention / feed-forward Linear layers of the 24 blocks (the context query
projection of the last block is skipped: its output is discarded), plus the new ET tensors; AdamW (lr 1e-5 constant,
weight decay 1e-4), gradient clipping at norm 1.0, global batch 64, BF16 transformer weights with float32 trainable
tensors, BF16 autocast forward, gradient checkpointing, no EMA, no classifier-free dropout.
"""
import hashlib
import io
import json
from contextlib import nullcontext

import numpy as np
import torch
from torch import nn

from .attention import ETAttention
from .convert import convert, load_et_state
from .lora import add_lora

TEXT_TOKENS = 333            # CLIP-L/G 77 + T5 256 (max_sequence_length=256)
FIRST_JOINT = 19             # joint attentions of blocks >= 19 are converted


class ETSD3Attention(ETAttention):
    fp32_remote = True

    def __init__(self, attn, text_tokens, kernel=7, shared=32, rule='global', impl='dense'):
        joint = attn.added_kv_proj_dim is not None
        super().__init__(attn.inner_dim, attn.heads, kernel, shared, text_tokens if joint else 0, rule, impl,
                         attn.to_q.weight.device, torch.float32)
        object.__setattr__(self, 'attn', attn)                  # teacher modules stay owned by the diffusers model

    @property
    def out_proj(self):                                        # frozen W_o (may carry LoRA during recovery)
        return self.attn.to_out[0]

    def heads(self, x):
        a, p, h, d = self.attn, self.prefix, self.num_heads, self.head_dim
        sh = lambda t: t.reshape(x.shape[0], -1, h, d).transpose(1, 2)
        img = x[:, p:]
        q, k, v = sh(a.to_q(img)), sh(a.to_k(img)), sh(a.to_v(img))
        q = a.norm_q(q) if a.norm_q is not None else q
        k = a.norm_k(k) if a.norm_k is not None else k
        if p:
            txt = x[:, :p]
            cq, ck, cv = sh(a.add_q_proj(txt)), sh(a.add_k_proj(txt)), sh(a.add_v_proj(txt))
            cq = a.norm_added_q(cq) if a.norm_added_q is not None else cq
            ck = a.norm_added_k(ck) if a.norm_added_k is not None else ck
            q, k, v = torch.cat([cq, q], 2), torch.cat([ck, k], 2), torch.cat([cv, v], 2)
        return q, k, v

    def outputs(self, x):
        """(image output, text output or None) in the diffusers convention."""
        a, p = self.attn, self.prefix
        ctx = self.mix(self.components(x)).to(a.to_out[0].weight.dtype)
        image = a.to_out[1](a.to_out[0](ctx[:, p:]))
        text = a.to_add_out(ctx[:, :p]) if p and not a.context_pre_only else None
        return image, text

    def forward(self, x):                                      # [text rows (0 if unused), image rows]; calibration view
        image, text = self.outputs(x)
        text = x[:, :self.prefix] * 0 if text is None else text.to(image.dtype)
        return torch.cat([text, image], 1)


class ETSD3Processor(nn.Module):
    """diffusers attention processor that runs an ETSD3Attention."""

    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, **kwargs):
        m = self.module
        x = hidden_states if not m.prefix else torch.cat([encoder_hidden_states, hidden_states], 1)
        image, text = m.outputs(x)
        if encoder_hidden_states is None:
            return image.to(hidden_states.dtype)
        return image.to(hidden_states.dtype), (None if text is None else text.to(encoder_hidden_states.dtype))


def sd35_targets(transformer, first_joint=FIRST_JOINT):
    """Converted attention modules in forward order: (name, module)."""
    out = []
    for i, blk in enumerate(transformer.transformer_blocks):
        if i >= first_joint:
            out.append((f'transformer_blocks.{i}.attn', blk.attn))
        if getattr(blk, 'attn2', None) is not None:
            out.append((f'transformer_blocks.{i}.attn2', blk.attn2))
    return out


def sd3_io(args, kwargs, out):
    """Calibration (input, target) of one diffusers Attention call: x = [text; image], target text rows unused."""
    hidden, enc = kwargs.get('hidden_states', args[0] if args else None), kwargs.get('encoder_hidden_states')
    if enc is None:
        return hidden, out
    return torch.cat([enc, hidden], 1), torch.cat([torch.zeros_like(enc), out[0]], 1)


def _sites(transformer, text_tokens, kernel, shared, rule, impl, first_joint):
    targets = [a for _, a in sd35_targets(transformer, first_joint)]
    procs = [a.processor for a in targets]
    make = lambda i, a: ETSD3Attention(a, text_tokens, kernel, shared, rule, impl)
    install = lambda i, et: targets[i].set_processor(procs[i] if et is None else ETSD3Processor(et))
    return targets, make, install


@torch.no_grad()
def convert_sd35(transformer, samples, text_tokens=TEXT_TOKENS, kernel=7, shared=32, rule='global', rounds=2,
                 sequential=False, impl='dense', first_joint=FIRST_JOINT, mb=1, log=print):
    """samples: list of dicts with x (noisy latent), t, ctx (prompt embeddings), pool (pooled embeddings).

    sequential=False fits every module on the teacher's own inputs (the configuration behind the paper's SD3.5
    numbers); sequential=True fits on the partially converted model's inputs (as for DiT)."""
    targets, make, install = _sites(transformer, text_tokens, kernel, shared, rule, impl, first_joint)
    run = lambda s: transformer(hidden_states=s['x'], timestep=s['t'], encoder_hidden_states=s['ctx'],
                                pooled_projections=s['pool'], return_dict=False)
    return convert(targets, make, install, run, samples, io=sd3_io, sequential=sequential, rounds=rounds, mb=mb, log=log)


def load_et_sd35(transformer, state, text_tokens=TEXT_TOKENS, kernel=7, shared=32, rule='global', impl='sparse',
                 first_joint=FIRST_JOINT):
    """Install ET processors and load a saved ET state (keys: <module name>.processor.module.<tensor>)."""
    targets, make, install = _sites(transformer, text_tokens, kernel, shared, rule, impl, first_joint)
    for i, a in enumerate(targets):
        install(i, make(i, a))
    return load_et_state(transformer, state)


# ----------------------------------------------------------------------------------------------- LoRA recovery
LORA_SEED = 117              # LoRA factors: CPU generator seeded with 117
TRAIN_SEED_OFFSET = 1729     # global RNG at the first update: seed + 1729
TEXT_MAX_LENGTH = 256


def add_lora_sd35(transformer, rank=8, seed=LORA_SEED):
    """Rank-r LoRA on every inherited attention / feed-forward Linear of the transformer blocks (named_modules order;
    ET processors excluded), for a converted transformer or the teacher. Returns the trainable tensor names."""
    targets = []
    for name, module in transformer.named_modules():
        if (name.startswith('transformer_blocks.') and isinstance(module, nn.Linear) and '.processor.' not in name
                and any(f'.{part}.' in name for part in ('attn', 'attn2', 'ff', 'ff_context'))):
            if name.endswith('.attn.add_q_proj') and transformer.transformer_blocks[int(name.split('.')[1])].context_pre_only:
                continue                                       # last block: text output is discarded
            parent, child = name.rsplit('.', 1)
            targets.append((transformer.get_submodule(parent), child, 1))
    return add_lora(transformer, targets, rank, seed, proxy=True)


def read_rows(path):
    """JSON lines {id, image, caption[, sha256]}; ids must be unique."""
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError('repeated rows')
    return rows


def load_image(row, resolution=1024):
    """Resize the short side to `resolution` (bicubic), center crop, scale to [-1, 1]; [3, H, W] float32."""
    from PIL import Image, ImageOps
    with open(row['image'], 'rb') as f:
        raw = f.read()
    if row.get('sha256') and hashlib.sha256(raw).hexdigest() != row['sha256']:
        raise ValueError(f'image bytes changed: {row["id"]}')
    with Image.open(io.BytesIO(raw)) as source:
        source.load()
        image = ImageOps.exif_transpose(source).convert('RGB')
    w, h = image.size
    scale = resolution / min(w, h)
    image = image.resize((round(w * scale), round(h * scale)), Image.Resampling.BICUBIC)
    w, h = image.size
    x, y = (w - resolution) // 2, (h - resolution) // 2
    array = np.array(image.crop((x, y, x + resolution, y + resolution)), copy=True)
    return torch.from_numpy(array).permute(2, 0, 1).float().div_(127.5).sub_(1)


@torch.no_grad()
def encode_batch(pipe, rows, device, resolution=1024, vae_microbatch=1, text_microbatch=8):
    """VAE posterior samples (shifted, scaled) and prompt embeddings (no classifier-free branch) of training rows."""
    images = torch.stack([load_image(r, resolution) for r in rows])
    latents = []
    for pixels in images.split(vae_microbatch):
        dist = pipe.vae.encode(pixels.to(device)).latent_dist
        latents.append((dist.sample() - pipe.vae.config.shift_factor) * pipe.vae.config.scaling_factor)
    prompts = [r['caption'] for r in rows]
    contexts, pools = [], []
    for i in range(0, len(prompts), text_microbatch):
        c, _, p, _ = pipe.encode_prompt(prompts[i:i + text_microbatch], None, None, device=torch.device(device),
                                        do_classifier_free_guidance=False, max_sequence_length=TEXT_MAX_LENGTH)
        contexts.append(c); pools.append(p)
    return torch.cat(latents), torch.cat(contexts), torch.cat(pools)


def flow_inputs(z, scheduler):
    """Logit-normal timestep indices into the scheduler's training schedule (shift 3 for SD3.5); the target is the
    velocity noise - z. Integer indexing avoids BF16 timestep aliasing."""
    indices = (torch.randn(len(z)).sigmoid() * scheduler.config.num_train_timesteps).long()
    sigmas = scheduler.sigmas[indices].to(device=z.device, dtype=torch.float32).view(-1, 1, 1, 1)
    times = scheduler.timesteps[indices].to(device=z.device, dtype=torch.float32)
    noise = torch.randn_like(z, dtype=torch.float32)
    return (1 - sigmas) * z.float() + sigmas * noise, times, noise - z.float()


def flow_loss(model, x, t, target, context, pooled, autocast=False):
    """Per-sample flow-matching MSE [b] (float32)."""
    with torch.autocast('cuda', dtype=torch.bfloat16) if autocast else nullcontext():
        pred = model(hidden_states=x, timestep=t, encoder_hidden_states=context, pooled_projections=pooled,
                     return_dict=False)[0]
    return (pred.float() - target.float()).square().flatten(1).mean(1)


def lora_step(model, opt, x, t, target, context, pooled, microbatch, max_grad_norm=1.0, autocast=False):
    """One update on a global batch (mean loss, accumulated over micro-batches, gradient clipping)."""
    if len(x) % microbatch:
        raise ValueError('micro-batch must divide the global batch')
    params = [p for g in opt.param_groups for p in g['params']]
    opt.zero_grad(set_to_none=True)
    total = 0.
    for lo in range(0, len(x), microbatch):
        sl = slice(lo, lo + microbatch)
        loss = flow_loss(model, x[sl], t[sl], target[sl], context[sl], pooled[sl], autocast).sum() / len(x)
        if not torch.isfinite(loss):
            raise FloatingPointError('non-finite flow-matching loss')
        loss.backward()
        total += float(loss.detach())
    if any(p.grad is None for p in params):
        raise FloatingPointError('missing gradient')
    norm = torch.nn.utils.clip_grad_norm_(params, max_grad_norm, error_if_nonfinite=True)
    opt.step()
    return total, float(norm)


# ----------------------------------------------------------------------------------------------- sampling
def load_pipeline(model_path, device, transformer=None, revision=None):
    """SD3.5 pipeline with BF16 text encoders and an FP32 VAE (the VAE requests force_upcast)."""
    from diffusers import AutoencoderKL, StableDiffusion3Pipeline
    vae = AutoencoderKL.from_pretrained(model_path, subfolder='vae', revision=revision, torch_dtype=torch.float32)
    pipe = StableDiffusion3Pipeline.from_pretrained(model_path, transformer=None, vae=vae, revision=revision,
                                                    torch_dtype=torch.bfloat16)
    for module in (pipe.text_encoder, pipe.text_encoder_2, pipe.text_encoder_3):
        module.eval().requires_grad_(False).to(device)
    pipe.vae.eval().requires_grad_(False).to(device=device, dtype=torch.float32)
    if transformer is not None:
        pipe.register_modules(transformer=transformer)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def noise_for(benchmark, item_id, replica, seed, channels=16, latent_size=128):
    """Initial latent fixed by (benchmark, prompt id, replica, seed) only, identical for every model."""
    key = {'benchmark': benchmark, 'id': item_id, 'replica': replica, 'seed': seed}
    image_seed = int(hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16], 16) % (2 ** 63 - 1)
    gen = torch.Generator(device='cpu').manual_seed(image_seed)
    return torch.randn(1, channels, latent_size, latent_size, generator=gen, dtype=torch.float32)


@torch.no_grad()
def encode_prompt(pipe, prompt, device, negative_prompt=''):
    c, n, p, npool = pipe.encode_prompt(prompt=prompt, prompt_2=None, prompt_3=None, negative_prompt=negative_prompt,
                                        device=torch.device(device), num_images_per_prompt=1,
                                        do_classifier_free_guidance=True, max_sequence_length=TEXT_MAX_LENGTH)
    return dict(prompt_embeds=c, negative_prompt_embeds=n, pooled_prompt_embeds=p, negative_pooled_prompt_embeds=npool)


@torch.no_grad()
def sample_image(pipe, embeddings, noise, resolution=1024, steps=28, guidance=3.5, device='cuda'):
    """BF16-autocast denoising, then FP32 VAE decoding; returns an RGB uint8 array."""
    with torch.autocast(torch.device(device).type, dtype=torch.bfloat16):
        latents = pipe(**embeddings, height=resolution, width=resolution, num_inference_steps=steps,
                       guidance_scale=guidance, latents=noise.clone().to(device), max_sequence_length=TEXT_MAX_LENGTH,
                       output_type='latent', return_dict=False)[0]
    if not torch.isfinite(latents).all():
        raise FloatingPointError('non-finite latents')
    with torch.autocast(torch.device(device).type, enabled=False):
        decoded = pipe.vae.decode(latents.float() / pipe.vae.config.scaling_factor + pipe.vae.config.shift_factor,
                                  return_dict=False)[0]
    return np.asarray(pipe.image_processor.postprocess(decoded, output_type='pil')[0])
