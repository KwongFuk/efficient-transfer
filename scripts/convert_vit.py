"""Convert a timm DeiT / ViT classifier to ET with N unlabeled images and evaluate it on ImageNet.

  python scripts/convert_vit.py --model deit_small_patch16_224 --calib /path/to/imagenet/train --num-images 1024 \
      --val /path/to/imagenet/val --out deit_s_et.pt
  python scripts/convert_vit.py --model deit_small_patch16_224 --load deit_s/et_state.safetensors --val /path/to/imagenet/val
  # DeiT-B@384 at 768x768 (position embedding resampled, full-image crop, 142 shared keys)
  python scripts/convert_vit.py --model deit_base_patch16_384 --img-size 768 --crop-pct 1.0 --shared 142 \
      --load deit_b384/res768/et_state.safetensors --val /path/to/imagenet/val

--calib: a directory (images found recursively, sorted, a seeded random subset is used) or a file listing images
(JSON list of {"path": ...} or one path per line; the first N are used). Labels are never read for calibration.
--val: an ImageFolder directory (class sub-folders in the standard sorted synset order) or a list file with labels.
--img-size other than the model's native size resamples the position embedding (et.vit.resize_pos_embed).
--out / --load: .safetensors (release format) or .pt.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from et.convert import et_state, read_et_state, save_et_safetensors                # noqa: E402
from et.vit import convert_vit, eval_transform, load_et_vit, resize_pos_embed      # noqa: E402

EXT = ('.jpg', '.jpeg', '.png', '.JPEG')


class Images(Dataset):
    def __init__(self, records, transform):
        self.records, self.transform = records, transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        path, label = self.records[i]
        with Image.open(path) as im:
            return self.transform(im.convert('RGB')), label


def read_list(path):
    text = Path(path).read_text()
    try:
        return [(r['path'], int(r.get('label', -1))) for r in json.loads(text)]
    except json.JSONDecodeError:
        rows = [line.split() for line in text.splitlines() if line.strip()]
        return [(r[0], int(r[1]) if len(r) > 1 else -1) for r in rows]


def calib_records(src, n, seed):
    if Path(src).is_dir():
        files = sorted(str(p) for p in Path(src).rglob('*') if p.suffix in EXT)
        return [(p, -1) for p in random.Random(seed).sample(files, n)]
    return read_list(src)[:n]


def val_records(src):
    if Path(src).is_dir():
        classes = sorted(d.name for d in Path(src).iterdir() if d.is_dir())
        return [(str(p), c) for c, name in enumerate(classes) for p in sorted((Path(src) / name).iterdir())]
    return read_list(src)


@torch.no_grad()
def evaluate(model, records, transform, device, batch, workers):
    loader = DataLoader(Images(records, transform), batch_size=batch, num_workers=workers)
    correct = n = 0
    for x, y in loader:
        correct += int((model(x.to(device)).argmax(-1).cpu() == y).sum()); n += len(y)
    return 100 * correct / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='deit_small_patch16_224')
    ap.add_argument('--checkpoint', help='teacher weights (default: timm pretrained)')
    ap.add_argument('--img-size', type=int, help='default: the model\'s native size'); ap.add_argument('--crop-pct', type=float, default=0.875)
    ap.add_argument('--calib'); ap.add_argument('--num-images', type=int, default=1024); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--kernel', type=int, default=7); ap.add_argument('--shared', type=int, default=32)
    ap.add_argument('--rule', default='global', choices=['global', 'delta'])
    ap.add_argument('--rounds', type=int, default=2); ap.add_argument('--microbatch', type=int, default=64)
    ap.add_argument('--sequential', action='store_true', help='fit on the partially converted model (default: teacher inputs)')
    ap.add_argument('--impl', default='dense', choices=['dense', 'sparse'], help='exact-branch evaluation used at test time')
    ap.add_argument('--out'); ap.add_argument('--load', help='evaluate a saved ET state instead of converting')
    ap.add_argument('--val'); ap.add_argument('--val-limit', type=int, default=0)
    ap.add_argument('--eval-teacher', action='store_true')
    ap.add_argument('--batch', type=int, default=125); ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--float64', action='store_true', help='calibrate and evaluate in float64 (slow; for checks)')
    ap.add_argument('--fast', action='store_true', help='evaluate with the fused Triton kernels (CUDA)')
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False

    import timm
    model = timm.create_model(a.model, pretrained=a.checkpoint is None)    # e.g. deit_base_patch16_384 for 384^2
    if a.checkpoint:
        sd = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
        model.load_state_dict(sd.get('model', sd), strict=True)
    native = model.patch_embed.img_size
    a.img_size = a.img_size or (native[0] if isinstance(native, (tuple, list)) else native)
    resize_pos_embed(model, a.img_size)
    model = model.to(a.device, torch.float64 if a.float64 else torch.float32).eval()
    tf = eval_transform(a.img_size, a.crop_pct)
    report = dict(args=vars(a))
    if a.val and a.eval_teacher:
        report['teacher_top1'] = evaluate(model, val_records(a.val)[:a.val_limit or None], tf, a.device, a.batch, a.workers)
        print('teacher top-1', report['teacher_top1'], flush=True)

    if a.load:
        load_et_vit(model, read_et_state(a.load), a.kernel, a.shared, a.rule, a.impl)
        model.to(a.device)
    else:
        recs = calib_records(a.calib, a.num_images, a.seed)
        loader = DataLoader(Images(recs, tf), batch_size=a.microbatch, num_workers=a.workers)
        images = torch.cat([x for x, _ in loader]).to(a.device, next(model.parameters()).dtype)
        tick = time.time()
        _, layers = convert_vit(model, images, a.kernel, a.shared, a.rule, a.rounds, a.microbatch, a.sequential, 'dense')
        report['calibration_seconds'] = time.time() - tick
        report['layers'] = [{k: v for k, v in r.items() if k != 'refine_log'} | dict(refine_log=r['refine_log'])
                            for r in layers]
        for blk in model.blocks:
            blk.attn.impl = a.impl
        if a.out:
            save_et_safetensors(model, a.out) if a.out.endswith('.safetensors') else torch.save(et_state(model), a.out)
    if a.fast:
        from et.fast import to_fast
        print('fused kernels on', to_fast(model), 'layers', flush=True)
    if a.val:
        report['et_top1'] = evaluate(model, val_records(a.val)[:a.val_limit or None], tf, a.device, a.batch, a.workers)
        print('ET top-1', report['et_top1'], flush=True)
    if a.out:
        Path(a.out).with_suffix('.json').write_text(json.dumps(report, indent=1, default=str))


if __name__ == '__main__':
    main()
