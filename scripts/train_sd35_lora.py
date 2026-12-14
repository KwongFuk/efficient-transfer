"""LoRA recovery of a converted SD3.5-Medium (optional; the paper's 800-update rows).

  python scripts/prepare_sd35_data.py --rows configs/sd35_lora_rows.txt --out-dir data/sd35_lora
  python scripts/train_sd35_lora.py --et-state sd35_et.pt --manifest data/sd35_lora/manifest.jsonl \
      --out runs/sd35_lora

Recipe: rank-8 LoRA on all attention / feed-forward Linear layers of the 24 blocks (336 matrices) plus the new ET
tensors (14,156,640 trainable values, float32; transformer weights BF16); flow-matching loss with logit-normal
timesteps (shift 3); AdamW, lr 1e-5 constant, weight decay 1e-4, gradient clipping 1.0; 800 updates of 64
image-caption pairs (51,200 rows of lehduong/flux_generated in the order of configs/sd35_lora_rows.txt, each used
once) at 1024x1024; micro-batch 4 with BF16 autocast and gradient checkpointing; no EMA. --teacher trains the same
LoRA on the softmax teacher (control row). One 141 GB GPU at micro-batch 4 (lower --microbatch on smaller GPUs; the
update does not change).

Writes <out>/step-<step>/lora.safetensors and et_state.safetensors (the release weight format) at each milestone
and a rolling <out>/checkpoint-latest.pt; rerun the same command to resume. Sample with scripts/sample_sd35.py
--et-state <out>/step-0000800/et_state.safetensors --lora <out>/step-0000800/lora.safetensors.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from et.dit import rng_state, seed_all, set_rng_state                                           # noqa: E402
from et.convert import read_et_state                                                            # noqa: E402
from et.lora import lora_optimizer, lora_state, save_recovered                                  # noqa: E402
from et.sd35 import (TRAIN_SEED_OFFSET, add_lora_sd35, encode_batch, flow_inputs, load_et_sd35,  # noqa: E402
                     load_pipeline, lora_step, read_rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='stabilityai/stable-diffusion-3.5-medium'); ap.add_argument('--revision')
    ap.add_argument('--et-state', help='output of scripts/convert_sd35.py (.pt or .safetensors)'); ap.add_argument('--teacher', action='store_true')
    ap.add_argument('--kernel', type=int, default=7); ap.add_argument('--shared', type=int, default=32)
    ap.add_argument('--manifest', required=True, help='output of scripts/prepare_sd35_data.py')
    ap.add_argument('--steps', type=int, default=800); ap.add_argument('--milestones', default='800')
    ap.add_argument('--batch', type=int, default=64); ap.add_argument('--microbatch', type=int, default=4)
    ap.add_argument('--lr', type=float, default=1e-5); ap.add_argument('--weight-decay', type=float, default=1e-4)
    ap.add_argument('--max-grad-norm', type=float, default=1.0); ap.add_argument('--rank', type=int, default=8)
    ap.add_argument('--resolution', type=int, default=1024); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--save-every', type=int, default=50); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    if a.teacher == bool(a.et_state):
        ap.error('give --et-state (converted model) or --teacher (control)')
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    from diffusers import SD3Transformer2DModel

    seed_all(a.seed)
    model = SD3Transformer2DModel.from_pretrained(a.model, subfolder='transformer', revision=a.revision,
                                                  torch_dtype=torch.bfloat16)
    if a.et_state:
        load_et_sd35(model, read_et_state(a.et_state), kernel=a.kernel, shared=a.shared, impl='dense')
    names = add_lora_sd35(model, a.rank)
    model.to('cuda').train()
    model.enable_gradient_checkpointing()
    pipe = load_pipeline(a.model, 'cuda', revision=a.revision)
    opt = lora_optimizer(model, a.lr, a.weight_decay, split_groups=True)
    rows = read_rows(a.manifest)
    if len(rows) < a.steps * a.batch:
        raise ValueError(f'manifest has {len(rows)} rows, need {a.steps * a.batch}')
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    (out / 'config.json').write_text(json.dumps(dict(args=vars(a), trainable_tensors=len(names),
                                                     trainable_values=count), indent=1))
    print(json.dumps(dict(trainable_tensors=len(names), trainable_values=count)), flush=True)
    milestones = {int(s) for s in a.milestones.split(',') if s} | {a.steps}

    ck = out / 'checkpoint-latest.pt'
    step, history = 0, []
    seed_all(a.seed + TRAIN_SEED_OFFSET)
    if ck.exists():
        st = torch.load(ck, map_location='cpu', weights_only=False)
        own = dict(model.named_parameters())
        with torch.no_grad():
            for n, v in st['model'].items():
                own[n].copy_(v)
        opt.load_state_dict(st['optimizer']); set_rng_state(st['rng']); step, history = st['step'], st['history']
        print(json.dumps(dict(resumed_at=step)), flush=True)

    def save():
        tmp = Path(str(ck) + '.tmp')
        torch.save(dict(model=lora_state(model), optimizer=opt.state_dict(), rng=rng_state(), step=step,
                        history=history), tmp)
        tmp.replace(ck)

    while step < a.steps:
        tick = time.perf_counter()
        z, context, pooled = encode_batch(pipe, rows[step * a.batch:(step + 1) * a.batch], 'cuda', a.resolution)
        x, t, target = flow_inputs(z, pipe.scheduler)
        loss, norm = lora_step(model, opt, x, t, target, context, pooled, a.microbatch, a.max_grad_norm, autocast=True)
        step += 1
        history.append(dict(step=step, loss=loss, grad_norm=norm, seconds=round(time.perf_counter() - tick, 2)))
        print(json.dumps(history[-1]), flush=True)
        if step % a.save_every == 0 or step in milestones:
            save()
        if step in milestones:
            save_recovered(model, out / f'step-{step:07d}')
    (out / 'history.json').write_text(json.dumps(history, indent=1))


if __name__ == '__main__':
    main()
