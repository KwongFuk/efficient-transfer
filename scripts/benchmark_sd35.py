"""SD3.5-Medium denoising latency: softmax teacher vs ET (fused kernels), batch 1 with classifier-free guidance.

  python scripts/benchmark_sd35.py --res 1024 2048

Protocol of the paper's latency numbers: float32 transformer weights, TF32 off, scaled_dot_product_attention with
the math backend, 28 flow-matching steps with guidance (one transformer call on the conditional + unconditional
pair per step), prompts pre-encoded, denoising only (no text encoders, no VAE), eager mode; one warm-up run, then
the mean of --runs timed runs. The ET attention core runs in BF16 inside the fused kernel (et.fast).
Timing does not depend on the weight values, so the transformer is built from its config with random weights and
the ET modules keep their initial parameters (no checkpoint or calibration needed).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from et.fast import to_fast                                                        # noqa: E402
from et.sd35 import TEXT_TOKENS, ETSD3Attention, ETSD3Processor, sd35_targets      # noqa: E402


def build(model_id, revision, et, kernel, shared):
    from diffusers import SD3Transformer2DModel
    config = SD3Transformer2DModel.load_config(model_id, subfolder='transformer', revision=revision)
    torch.manual_seed(0)
    model = SD3Transformer2DModel.from_config(config).to('cuda', torch.float32).eval().requires_grad_(False)
    if et:
        for _, attn in sd35_targets(model):
            attn.set_processor(ETSD3Processor(ETSD3Attention(attn, TEXT_TOKENS, kernel, shared, impl='sparse')))
        assert to_fast(model) == len(sd35_targets(model))
    return model


@torch.no_grad()
def denoise(model, scheduler, res, steps, guidance):
    cfg = model.config
    g = torch.Generator(device='cuda').manual_seed(0)
    latents = torch.randn(1, cfg.in_channels, res // 8, res // 8, generator=g, device='cuda')
    context = torch.randn(2, TEXT_TOKENS, cfg.joint_attention_dim, generator=g, device='cuda')
    pooled = torch.randn(2, cfg.pooled_projection_dim, generator=g, device='cuda')
    scheduler.set_timesteps(steps, device='cuda')
    for t in scheduler.timesteps:
        pred = model(hidden_states=torch.cat([latents] * 2), timestep=t.expand(2), encoder_hidden_states=context,
                     pooled_projections=pooled, return_dict=False)[0]
        uncond, cond = pred.chunk(2)                    # diffusers order: [negative, positive]
        latents = scheduler.step(uncond + guidance * (cond - uncond), t, latents, return_dict=False)[0]
    return latents


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='stabilityai/stable-diffusion-3.5-medium'); ap.add_argument('--revision')
    ap.add_argument('--res', type=int, nargs='+', default=[1024, 2048])
    ap.add_argument('--steps', type=int, default=28); ap.add_argument('--guidance', type=float, default=3.5)
    ap.add_argument('--runs', type=int, default=2)
    ap.add_argument('--kernel', type=int, default=7); ap.add_argument('--shared', type=int, default=32)
    a = ap.parse_args()
    from diffusers import FlowMatchEulerDiscreteScheduler
    from torch.nn.attention import SDPBackend, sdpa_kernel
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(a.model, subfolder='scheduler', revision=a.revision)
    rows = []
    for name in ('teacher', 'et'):
        model = build(a.model, a.revision, name == 'et', a.kernel, a.shared)
        for res in a.res:
            with sdpa_kernel(SDPBackend.MATH):
                denoise(model, scheduler, res, a.steps, a.guidance)                 # warm-up (kernel compilation)
                times = []
                for _ in range(a.runs):
                    torch.cuda.synchronize(); tick = time.perf_counter()
                    denoise(model, scheduler, res, a.steps, a.guidance)
                    torch.cuda.synchronize(); times.append(time.perf_counter() - tick)
            rows.append(dict(model=name, res=res, seconds=sum(times) / len(times), runs=times,
                             peak_gb=torch.cuda.max_memory_allocated() / 2 ** 30))
            print(json.dumps(rows[-1]), flush=True)
            torch.cuda.reset_peak_memory_stats()
        del model
        torch.cuda.empty_cache()
    for res in a.res:
        t, e = (next(r['seconds'] for r in rows if r['model'] == m and r['res'] == res) for m in ('teacher', 'et'))
        print(f'{res}x{res}: teacher {t:.2f} s, ET {e:.2f} s, speedup {t / e:.2f}x')
    print(json.dumps(dict(gpu=torch.cuda.get_device_name(), rows=rows)))


if __name__ == '__main__':
    main()
