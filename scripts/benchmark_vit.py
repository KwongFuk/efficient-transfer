"""Latency / throughput of a softmax ViT and its ET conversion (fused kernels) on one GPU.

  python scripts/benchmark_vit.py --model deit_base_patch16_384 --res 384 512 768 --dtype bf16

Timing does not depend on the calibrated values, so the ET modules keep their initial parameters (no calibration
data needed). Reports batch-1 latency (CUDA graph) and batch-N throughput, median of --repeat runs.
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from et.attention import ETViTAttention                                            # noqa: E402
from et.fast import to_fast                                                        # noqa: E402
from et.vit import num_prefix_tokens                                               # noqa: E402


def make(name, res, et, kernel, shared, dtype):
    import timm
    model = timm.create_model(name, pretrained=False, img_size=res).cuda().eval()
    if et:
        p = num_prefix_tokens(model)
        for blk in model.blocks:
            blk.attn = ETViTAttention(blk.attn, kernel, shared, p, impl='sparse')
        assert to_fast(model) == len(model.blocks)
    return model.to(dtype)


@torch.no_grad()
def latency_ms(model, x, iters):
    for _ in range(3):
        model(x)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        model(x)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    graph.replay()
    start.record()
    for _ in range(iters):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


@torch.no_grad()
def throughput(model, x, iters):
    for _ in range(3):
        model(x)
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        model(x)
    end.record()
    torch.cuda.synchronize()
    return x.shape[0] * iters / (start.elapsed_time(end) / 1e3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='deit_small_patch16_224')
    ap.add_argument('--res', type=int, nargs='+', default=[224, 384, 512, 768])
    ap.add_argument('--kernel', type=int, default=7)
    ap.add_argument('--shared', type=int, default=32)
    ap.add_argument('--dtype', choices=['fp32', 'fp16', 'bf16'], default='bf16')
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--iters', type=int, default=50)
    ap.add_argument('--repeat', type=int, default=3)
    args = ap.parse_args()
    dtype = {'fp32': torch.float32, 'fp16': torch.float16, 'bf16': torch.bfloat16}[args.dtype]
    torch.backends.cuda.matmul.allow_tf32 = False
    print(f'{torch.cuda.get_device_name()}  {args.model}  {args.dtype}  NAT{args.kernel}+{args.shared}')
    print(f'{"res":>5} {"arm":>8} {"batch-1 ms":>11} {f"batch-{args.batch} img/s":>16}')
    for res in args.res:
        for arm in ('softmax', 'ET'):
            model = make(args.model, res, arm == 'ET', args.kernel, args.shared, dtype)
            x1 = torch.randn(1, 3, res, res, device='cuda', dtype=dtype)
            xb = torch.randn(args.batch, 3, res, res, device='cuda', dtype=dtype)
            lat = sorted(latency_ms(model, x1, args.iters) for _ in range(args.repeat))[args.repeat // 2]
            thr = sorted(throughput(model, xb, args.iters) for _ in range(args.repeat))[args.repeat // 2]
            print(f'{res:>5} {arm:>8} {lat:>11.2f} {thr:>16.1f}')
            del model
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
