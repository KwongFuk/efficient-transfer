"""Triton helpers shared by the ET kernels."""
import torch
import triton
import triton.language as tl


@triton.jit
def _online(s, vv, mr, lr, acc, PREC: tl.constexpr):
    """One flash-style online-softmax step over a key block (masked scores = -inf)."""
    mn = tl.maximum(mr, tl.max(s, 1))
    ms_ = tl.where(mn == -float('inf'), 0., mn)
    alpha = tl.exp(mr - ms_)
    pe = tl.exp(s - ms_[:, None])
    lr = lr * alpha + tl.sum(pe, 1)
    acc = acc * alpha[:, None] + tl.dot(pe.to(vv.dtype), vv, input_precision=PREC)
    return mn, lr, acc


@triton.jit
def _gate_feature(kk, phiscale, GATE: tl.constexpr):
    """Per-key vector summed over the remote set by the mass gate: k (meank) or elu(k d^-1/4) + 1 (elu), FP32."""
    kf = kk.to(tl.float32)
    if GATE == 3:
        z = kf * phiscale
        kf = tl.where(z > 0., z, tl.exp(z) - 1.) + 1.
    return kf


def _prec(dt):
    """(PREC for the native-dtype dots, PREC_F for the FP32-operand dots): IEEE for an FP32 model, else TF32."""
    return ('ieee', 'ieee') if dt == torch.float32 else ('tf32', 'tf32')
