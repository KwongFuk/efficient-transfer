"""LoRA recovery of a converted DiT-XL/2 (optional; the paper's 250- and 1,000-update rows).

  CUBLAS_WORKSPACE_CONFIG=:4096:8 python scripts/train_dit_lora.py --dit-repo DiT \
      --checkpoint DiT-XL-2-256x256.pt --et-state dit_xl2_et.pt --train /path/to/imagenet/train --out runs/dit_lora

Recipe: rank-8 LoRA on attn.qkv (q, k, v pairs), the attention output projection, mlp.fc1 and mlp.fc2 of all 28
blocks plus the new ET tensors (7,484,288 trainable values); DiT's diffusion loss with class-label dropout;
AdamW, lr 1e-4 constant, weight decay 0; global batch 256 (micro-batch 16, BF16 autocast); one shuffled pass over
the ImageNet training images (one image per class held out), ADM center crop + horizontal flip; no EMA. The learning
rate is constant, so the 250- and 1,000-update states of one run are the paper's two checkpoints; --steps 5001 runs
the full epoch. --teacher trains the same LoRA on the softmax teacher (control rows). One 80 GB GPU.

Writes <out>/step-<step>/lora.safetensors and et_state.safetensors (the release weight format) at each milestone
and a rolling <out>/checkpoint-latest.pt; rerun the same command to resume. Sample with scripts/sample_dit.py
--et-state <out>/step-0001000/et_state.safetensors --lora <out>/step-0001000/lora.safetensors.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from et.convert import read_et_state                                                          # noqa: E402
from et.dit import (LATENT_SCALE, TrainImages, add_lora_dit, imagenet_train_records, load_et_dit,  # noqa: E402
                    seed_all, train_lora)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dit-repo', required=True); ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--model', default='DiT-XL/2'); ap.add_argument('--image-size', type=int, default=256)
    ap.add_argument('--et-state', help='output of scripts/convert_dit.py (.pt or .safetensors)'); ap.add_argument('--teacher', action='store_true')
    ap.add_argument('--kernel', type=int, default=7); ap.add_argument('--shared', type=int, default=32)
    ap.add_argument('--vae', default='stabilityai/sd-vae-ft-mse'); ap.add_argument('--train', required=True)
    ap.add_argument('--steps', type=int, default=1000); ap.add_argument('--milestones', default='250,1000')
    ap.add_argument('--batch', type=int, default=256); ap.add_argument('--microbatch', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1e-4); ap.add_argument('--rank', type=int, default=8)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--save-every', type=int, default=50); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    if a.teacher == bool(a.et_state):
        ap.error('give --et-state (converted model) or --teacher (control)')
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)                     # needs CUBLAS_WORKSPACE_CONFIG=:4096:8
    seed_all(a.seed)
    sys.path.insert(0, a.dit_repo)
    from diffusers.models import AutoencoderKL
    from diffusion import create_diffusion
    from models import DiT_models

    model = DiT_models[a.model](input_size=a.image_size // 8, num_classes=1000)
    model.load_state_dict(torch.load(a.checkpoint, map_location='cpu', weights_only=False), strict=True)
    if a.et_state:
        load_et_dit(model, read_et_state(a.et_state), a.kernel, a.shared, impl='dense')
    names = add_lora_dit(model, a.rank, a.seed + 991)
    model = model.cuda().train()
    vae = AutoencoderKL.from_pretrained(a.vae).cuda().eval().requires_grad_(False)
    encode = lambda x: vae.encode(x).latent_dist.sample() * LATENT_SCALE
    records = imagenet_train_records(a.train)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    (out / 'config.json').write_text(json.dumps(dict(args=vars(a), train_images=len(records), trainable_tensors=len(names),
                                                     trainable_values=count), indent=1))
    print(json.dumps(dict(train_images=len(records), trainable_tensors=len(names), trainable_values=count)))
    milestones = tuple(int(s) for s in a.milestones.split(',') if s)
    train_lora(model, encode, create_diffusion(timestep_respacing=''), TrainImages(records, a.seed, a.image_size), out,
               a.steps, a.batch, a.microbatch, a.lr, a.seed, milestones, a.save_every, a.workers)


if __name__ == '__main__':
    main()
