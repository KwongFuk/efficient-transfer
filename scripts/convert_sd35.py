"""Convert SD3.5-Medium (diffusers) to ET: 13 attn2 modules + joint attention of blocks 19-23.

  python scripts/convert_sd35.py --model stabilityai/stable-diffusion-3.5-medium --data captions.jsonl --out sd35_et.pt

--data: JSON lines {"image": path, "caption": text} of training images (never benchmark prompts). Paper setting:
32 fit images at 1024x1024; each is VAE-encoded (latent sample), noised at one random step from each of 4 strata of
the 28-step flow-matching schedule (x_t = (1 - sigma) z + sigma * noise), and paired with its caption and with the
empty prompt (CFG branch) -> 256 samples of 333 text + 4,096 image tokens. All modules are fitted on the teacher's
own inputs (the configuration behind the paper's SD3.5 numbers; --sequential fits on the partially converted model).
Calibration runs in float32 and needs one 80 GB GPU. For sampling, load the state into a pipeline with
et.sd35.load_et_sd35(pipe.transformer, state) (impl='sparse' avoids N x N masks).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from et.convert import et_state, save_et_safetensors                               # noqa: E402
from et.sd35 import TEXT_TOKENS, convert_sd35                                      # noqa: E402


@torch.no_grad()
def calibration_samples(a, device):
    from diffusers import AutoencoderKL, StableDiffusion3Pipeline
    rows = [json.loads(line) for line in open(a.data)]
    pick = [rows[i] for i in np.random.default_rng(a.seed).permutation(len(rows))[:a.images]]
    vae = AutoencoderKL.from_pretrained(a.model, subfolder='vae', torch_dtype=torch.float32).to(device).eval()
    pipe = StableDiffusion3Pipeline.from_pretrained(a.model, transformer=None, vae=vae, torch_dtype=torch.bfloat16)
    for enc in (pipe.text_encoder, pipe.text_encoder_2, pipe.text_encoder_3):
        enc.to(device).eval()
    pipe.scheduler.set_timesteps(a.steps, device='cpu')
    timesteps, sigmas = pipe.scheduler.timesteps.float(), pipe.scheduler.sigmas.float()
    strata = np.array_split(np.arange(len(timesteps)), a.strata)
    gen, rng = torch.Generator().manual_seed(a.seed), np.random.default_rng(a.seed + 1)
    out = []
    for row in pick:
        with Image.open(row['image']) as im:
            im = ImageOps.exif_transpose(im).convert('RGB')
            s = a.resolution / min(im.size)
            im = im.resize((round(im.size[0] * s), round(im.size[1] * s)), Image.Resampling.BICUBIC)
            x0, y0 = (im.size[0] - a.resolution) // 2, (im.size[1] - a.resolution) // 2
            arr = np.array(im.crop((x0, y0, x0 + a.resolution, y0 + a.resolution)))
        pix = torch.from_numpy(arr).permute(2, 0, 1).float().div(127.5).sub(1)[None].to(device)
        dist = vae.encode(pix).latent_dist
        z = (dist.mean + dist.std * torch.randn(dist.mean.shape, generator=gen).to(device)
             - vae.config.shift_factor) * vae.config.scaling_factor
        ctx, nctx, pool, npool = pipe.encode_prompt(prompt=row['caption'], prompt_2=None, prompt_3=None,
                                                    negative_prompt='', device=torch.device(device),
                                                    do_classifier_free_guidance=True, max_sequence_length=256)
        for st in strata:
            idx = int(rng.choice(st))
            sigma = float(sigmas[idx])
            xt = (1 - sigma) * z + sigma * torch.randn(z.shape, generator=gen).to(device)
            for c, p in ((ctx, pool), (nctx, npool)):
                out.append(dict(x=xt.float(), t=timesteps[idx:idx + 1].to(device), ctx=c.float(), pool=p.float()))
    del pipe, vae
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='stabilityai/stable-diffusion-3.5-medium'); ap.add_argument('--data', required=True)
    ap.add_argument('--images', type=int, default=32); ap.add_argument('--resolution', type=int, default=1024)
    ap.add_argument('--steps', type=int, default=28); ap.add_argument('--strata', type=int, default=4)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--kernel', type=int, default=7); ap.add_argument('--shared', type=int, default=32)
    ap.add_argument('--rule', default='global', choices=['global', 'delta']); ap.add_argument('--rounds', type=int, default=2)
    ap.add_argument('--sequential', action='store_true'); ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    from diffusers import SD3Transformer2DModel
    samples = calibration_samples(a, a.device)
    model = SD3Transformer2DModel.from_pretrained(a.model, subfolder='transformer', torch_dtype=torch.float32)
    model = model.to(a.device).eval().requires_grad_(False)
    _, layers = convert_sd35(model, samples, TEXT_TOKENS, a.kernel, a.shared, a.rule, a.rounds, a.sequential)
    save_et_safetensors(model, a.out) if a.out.endswith('.safetensors') else torch.save(et_state(model), a.out)
    Path(a.out).with_suffix('.json').write_text(json.dumps(dict(args=vars(a), layers=layers), indent=1, default=str))


if __name__ == '__main__':
    main()
