"""GenEval / DPG-Bench image sets of SD3.5-Medium: teacher, ET, or ET + LoRA.

1024x1024, 28 flow-matching steps, guidance 3.5, empty negative prompt, 4 images per prompt, T5 prompt length 256.
BF16 transformer weights with BF16 autocast (a LoRA file is merged into the weights in float32 and rounded once),
float32 VAE decoding, TF32 off. The initial noise of every image depends only on (benchmark, prompt id, replica, seed), so all models see
the same noise. Work is split with --shard / --shards; finished images are skipped.

  python scripts/sample_sd35.py --benchmark geneval --prompts geneval/prompts/evaluation_metadata.jsonl \
      --et-state sd35_medium/et_lora800/et_state.safetensors --lora sd35_medium/et_lora800/lora.safetensors \
      --out samples/et_lora/geneval --shard 0 --shards 8
  # teacher: omit --et-state; teacher + LoRA control: --lora only

Output layout (evaluator inputs)
  geneval: <out>/<00000>/metadata.jsonl, <out>/<00000>/samples/0000.png ... 0003.png
  dpg:     <out>/individual/<id>/samples/000k.png and the 2x2 grid <out>/dpg/<id>.png
Scores: the official GenEval (object detector) and DPG-Bench (mPLUG-large judge) evaluation code.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from et.convert import read_et_state                                                        # noqa: E402
from et.lora import merge_lora                                                              # noqa: E402
from et.sd35 import encode_prompt, load_et_sd35, load_pipeline, noise_for, sample_image     # noqa: E402


def load_prompts(benchmark, path):
    """GenEval: evaluation_metadata.jsonl (ids 00000, ...). DPG-Bench: the prompts directory (id = file stem)."""
    path = Path(path)
    if benchmark == 'geneval':
        meta = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        return [dict(id=f'{i:05d}', prompt=m['prompt'], metadata=m) for i, m in enumerate(meta)]
    files = sorted(path.glob('*.txt'), key=lambda p: p.stem)
    return [dict(id=p.stem, prompt=p.read_text().strip()) for p in files]


def save_png(path, pixels):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp.png')
    Image.fromarray(pixels).save(tmp, format='PNG')
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--benchmark', required=True, choices=['geneval', 'dpg'])
    ap.add_argument('--prompts', required=True, help='GenEval evaluation_metadata.jsonl or DPG-Bench prompts directory')
    ap.add_argument('--out', required=True)
    ap.add_argument('--model', default='stabilityai/stable-diffusion-3.5-medium'); ap.add_argument('--revision')
    ap.add_argument('--et-state', help='et_state.safetensors / .pt (omit for the teacher)')
    ap.add_argument('--lora', help='lora.safetensors (merged into the transformer weights)')
    ap.add_argument('--kernel', type=int, default=7); ap.add_argument('--shared', type=int, default=32)
    ap.add_argument('--resolution', type=int, default=1024); ap.add_argument('--steps', type=int, default=28)
    ap.add_argument('--guidance', type=float, default=3.5); ap.add_argument('--images-per-prompt', type=int, default=4)
    ap.add_argument('--seed', type=int, default=3401)
    ap.add_argument('--shard', type=int, default=0); ap.add_argument('--shards', type=int, default=1)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    from diffusers import SD3Transformer2DModel

    rows = load_prompts(a.benchmark, a.prompts)
    out = Path(a.out)
    todo = []
    for i in np.array_split(np.arange(len(rows)), a.shards)[a.shard]:
        row = rows[i]
        base = out / (row['id'] if a.benchmark == 'geneval' else f'individual/{row["id"]}')
        todo.append((row, base, [base / 'samples' / f'{r:04d}.png' for r in range(a.images_per_prompt)]))
    if all(p.exists() for _, _, pngs in todo for p in pngs) and a.benchmark == 'geneval':
        print('shard complete'); return

    model = SD3Transformer2DModel.from_pretrained(a.model, subfolder='transformer', revision=a.revision,
                                                  torch_dtype=torch.bfloat16)
    if a.lora:
        merge_lora(model, a.lora)
    if a.et_state:
        load_et_sd35(model, read_et_state(a.et_state), kernel=a.kernel, shared=a.shared)
    model.to('cuda').eval().requires_grad_(False)
    pipe = load_pipeline(a.model, 'cuda', transformer=model, revision=a.revision)

    for row, base, pngs in todo:
        if a.benchmark == 'geneval':
            base.mkdir(parents=True, exist_ok=True)
            (base / 'metadata.jsonl').write_text(json.dumps(row['metadata'], ensure_ascii=False) + '\n')
        embeddings = None
        for replica, png in enumerate(pngs):
            if png.exists():
                continue
            if embeddings is None:
                embeddings = encode_prompt(pipe, row['prompt'], 'cuda')
            noise = noise_for(a.benchmark, row['id'], replica, a.seed, 16, a.resolution // 8)
            save_png(png, sample_image(pipe, embeddings, noise, a.resolution, a.steps, a.guidance, 'cuda'))
        if a.benchmark == 'dpg':
            grid = out / 'dpg' / f'{row["id"]}.png'
            if not grid.exists():
                arrays = [np.asarray(Image.open(p).convert('RGB')) for p in pngs]
                save_png(grid, np.concatenate([np.concatenate(arrays[:2], 1), np.concatenate(arrays[2:], 1)], 0))
        print(f'{a.benchmark} {row["id"]} done', flush=True)


if __name__ == '__main__':
    main()
