"""Convert DiT-XL/2 (256x256, official DiT code) to ET by sequential calibration.

  git clone https://github.com/facebookresearch/DiT   # models.py, diffusion/
  python scripts/convert_dit.py --dit-repo DiT --checkpoint DiT-XL-2-256x256.pt --vae stabilityai/sd-vae-ft-mse \
      --train /path/to/imagenet/train --out dit_xl2_et.pt

Calibration data (paper setting): 384 fit images from the ImageNet train split (seeded random subset), each encoded by
the VAE, noised at 4 stratified timesteps (one uniform draw in each quarter of [0, 999]) and paired with its class
label and with the null label 1000 -> 3,072 (x_t, t, y) samples. Labels only select the conditioning, as in
classifier-free guidance sampling. Layers are calibrated in order on the partially converted model.
Sampling / FID: load the state with et.dit.load_et_dit(model, state) inside the official sample.py / sample_ddp.py
(250 DDPM steps, CFG 1.5, FID-50K with the ADM evaluation suite).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from et.convert import et_state, save_et_safetensors                               # noqa: E402
from et.dit import convert_dit                                                     # noqa: E402


def center_crop_arr(pil_image, image_size):
    """ADM center crop (as in the official DiT train.py)."""
    while min(*pil_image.size) >= 2 * image_size:
        pil_image = pil_image.resize(tuple(x // 2 for x in pil_image.size), resample=Image.BOX)
    scale = image_size / min(*pil_image.size)
    pil_image = pil_image.resize(tuple(round(x * scale) for x in pil_image.size), resample=Image.BICUBIC)
    arr = np.array(pil_image)
    y, x = (arr.shape[0] - image_size) // 2, (arr.shape[1] - image_size) // 2
    return arr[y:y + image_size, x:x + image_size]


@torch.no_grad()
def calibration_samples(a, diffusion, device):
    from diffusers.models import AutoencoderKL
    classes = sorted(d.name for d in Path(a.train).iterdir() if d.is_dir())
    files = [(p, c) for c, name in enumerate(classes) for p in sorted((Path(a.train) / name).iterdir())]
    order = np.random.default_rng(a.seed).permutation(len(files))[:a.images]
    vae = AutoencoderKL.from_pretrained(a.vae).to(device).eval()
    gen = torch.Generator(device=device).manual_seed(a.seed + 1)
    trng = np.random.default_rng(a.seed + 2)
    width = 1000 // a.timesteps
    xs, ts, ys = [], [], []
    for i in order:
        path, label = files[i]
        with Image.open(path) as im:
            arr = center_crop_arr(im.convert('RGB'), a.image_size)
        img = torch.from_numpy(arr).permute(2, 0, 1).float().div(127.5).sub(1)[None].to(device)
        lat = vae.encode(img).latent_dist.sample(generator=gen) * 0.18215
        for b in range(a.timesteps):
            t = torch.tensor([b * width + int(trng.integers(0, width))], device=device)
            noisy = diffusion.q_sample(lat, t, noise=torch.randn(lat.shape, generator=gen, device=device))
            for y in (label, 1000):                                  # class-conditional and null (CFG) branch
                xs.append(noisy); ts.append(t); ys.append(y)
    x, t, y = torch.cat(xs), torch.cat(ts), torch.tensor(ys, device=device)
    return [dict(x=x[s:s + a.batch], t=t[s:s + a.batch], y=y[s:s + a.batch]) for s in range(0, len(x), a.batch)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dit-repo', required=True); ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--model', default='DiT-XL/2'); ap.add_argument('--image-size', type=int, default=256)
    ap.add_argument('--vae', default='stabilityai/sd-vae-ft-mse'); ap.add_argument('--train', required=True)
    ap.add_argument('--images', type=int, default=384); ap.add_argument('--timesteps', type=int, default=4)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--kernel', type=int, default=7); ap.add_argument('--shared', type=int, default=32)
    ap.add_argument('--rule', default='global', choices=['global', 'delta']); ap.add_argument('--rounds', type=int, default=2)
    ap.add_argument('--parallel', action='store_true', help='fit on teacher inputs instead (ablation)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    sys.path.insert(0, a.dit_repo)
    from diffusion import create_diffusion
    from models import DiT_models
    model = DiT_models[a.model](input_size=a.image_size // 8, num_classes=1000)
    model.load_state_dict(torch.load(a.checkpoint, map_location='cpu', weights_only=False), strict=True)
    model = model.to(a.device).eval()
    samples = calibration_samples(a, create_diffusion(timestep_respacing=''), a.device)
    _, layers = convert_dit(model, samples, a.kernel, a.shared, a.rule, a.rounds, sequential=not a.parallel,
                            mb=a.batch)
    save_et_safetensors(model, a.out) if a.out.endswith('.safetensors') else torch.save(et_state(model), a.out)
    Path(a.out).with_suffix('.json').write_text(json.dumps(dict(args=vars(a), layers=layers), indent=1, default=str))


if __name__ == '__main__':
    main()
