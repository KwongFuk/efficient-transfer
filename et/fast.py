"""Fused Triton inference for converted models (rule 'global').

    from et.fast import to_fast
    to_fast(model)          # after convert_* / load_et_*; returns the number of accelerated modules

ViT / DiT layers (ETViTAttention) run et/kernels/vit_kernel.py: two GEMMs and four Triton launches per layer.
SD3.5 layers (ETSD3Attention) run the text rows with SDPA and the image rows with et/kernels/sd35_kernel.py.
The operator and the parameters are unchanged (the module class is swapped in place, the state dict stays the same).
Anything the kernels do not cover (CPU tensors, rule 'delta', q/k norms on ViT layers, non-square grids, head dims
outside 16..128) falls back to the reference implementation in et/attention.py.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .attention import ETViTAttention

GATE_CODE = {'count': 1, 'meank': 2, 'elu': 3}
INTERPRET = False            # tests: run the Triton kernels on CPU tensors (TRITON_INTERPRET=1)


def _grid_ok(mod, n, device):
    length = n - mod.prefix
    side = math.isqrt(length)
    d = mod.head_dim
    return ((device.type == 'cuda' or INTERPRET) and mod.rule == 'global' and side * side == length
            and side >= mod.kernel >= 1 and mod.shared <= length and 16 <= d <= 128 and d % 8 == 0)


def _fp32_params(mod):
    """key_scale, gain, readout as contiguous FP32, cached until a parameter changes."""
    prm = (mod.key_scale, mod.gain, mod.readout)
    key = tuple((t.data_ptr(), t._version, t.dtype) for t in prm)
    cache = getattr(mod, '_fast_params', None)
    if cache is None or cache[0] != key:
        cache = (key, tuple(t.detach().float().contiguous() for t in prm))
        object.__setattr__(mod, '_fast_params', cache)
    return cache[1]


class FastETViTAttention(ETViTAttention):
    """ETViTAttention whose forward runs the fused kernel when supported."""

    def _packed_weight(self, dtype):
        """[W_qkv; W_gate] padded to a multiple of 16 rows, cached per dtype and parameter version."""
        mods = (self.qkv, self.gate)
        key = (dtype,) + tuple((m.weight.data_ptr(), m.weight._version) for m in mods)
        cache = getattr(self, '_fast_weight', None)
        if cache is None or cache[0] != key:
            w = torch.cat([m.weight.to(dtype) for m in mods], 0)
            b = torch.cat([(m.bias if m.bias is not None else m.weight.new_zeros(m.weight.shape[0])).to(dtype)
                           for m in mods])
            pad = -w.shape[0] % 16
            cache = (key, F.pad(w, (0, 0, 0, pad)).detach(), F.pad(b, (0, pad)).detach())
            object.__setattr__(self, '_fast_weight', cache)
        return cache[1], cache[2]

    def _supported(self, x):
        return (_grid_ok(self, x.shape[1], x.device) and isinstance(self.q_norm, nn.Identity)
                and isinstance(self.k_norm, nn.Identity))

    def forward(self, x):
        if not self._supported(x):
            return super().forward(x)
        from .kernels.vit_kernel import fused_context6
        dt = x.dtype
        if torch.is_autocast_enabled() and dt == torch.float32:
            x = x.to(torch.get_autocast_gpu_dtype())
        b, n, c = x.shape
        w, bias = self._packed_weight(x.dtype)
        y = F.linear(x, w, bias)                                          # [B, N, 3C + H (+pad)]
        key_scale, gain, readout = _fp32_params(self)
        ctx = fused_context6(y, b=b, n=n, c=c, p=self.prefix, h=self.num_heads, d=self.head_dim, ks=self.kernel,
                             m=self.shared, gate_code=GATE_CODE[self.mass_phi], center=True, key_scale=key_scale,
                             gain=gain, readout=readout)
        return self.out_proj(ctx.to(self.out_proj.weight.dtype)).to(dt)


def _sd3_classes():
    from .sd35 import ETSD3Attention

    class FastETSD3Attention(ETSD3Attention):
        """ETSD3Attention whose outputs() runs SDPA for the text rows and the fused kernel for the image rows.
        compute_dtype: dtype of the attention core on CUDA (bfloat16, the setting of the timed implementation)."""
        compute_dtype = torch.bfloat16

        def outputs(self, x):
            if not _grid_ok(self, x.shape[1], x.device):
                return super().outputs(x)
            from .kernels.sd35_kernel import context6
            a, p, h, d = self.attn, self.prefix, self.num_heads, self.head_dim
            b, n, c = x.shape
            dt = self.compute_dtype if x.is_cuda else x.dtype
            q, k, v = self.heads(x)                                       # [B, H, N, d], q / k RMS-normalized
            width = 3 * c + h
            y = x.new_empty(b, n, width + (-width % 16), dtype=dt)
            for i, z in enumerate((q, k, v)):
                y[..., i * c:(i + 1) * c].view(b, n, h, d).copy_(z.transpose(1, 2))
            y[:, p:, 3 * c:width] = self.gate(x[:, p:].to(self.gate.weight.dtype)).to(dt)
            key_scale, gain, readout = _fp32_params(self)
            text = None
            if p and not a.context_pre_only:                              # text rows: full softmax over all keys
                o = F.scaled_dot_product_attention(q[:, :, :p].to(dt), k.to(dt), v.to(dt))
                text = a.to_add_out(o.transpose(1, 2).reshape(b, p, c).to(a.to_add_out.weight.dtype))
            ctx = context6(y, b=b, n=n, c=c, p=p, h=h, d=d, ks=self.kernel, m=self.shared,
                           gate_code=GATE_CODE[self.mass_phi], center=True, key_scale=key_scale, gain=gain,
                           readout=readout)
            image = a.to_out[1](a.to_out[0](ctx.to(a.to_out[0].weight.dtype)))
            return image, text

    return ETSD3Attention, FastETSD3Attention


def to_fast(model):
    """Swap every converted attention module of `model` to its fused-kernel class; returns the count.
    LoRA adapters must be folded in first (et.lora.merge_lora)."""
    from .lora import LoRALinear
    if any(isinstance(m, LoRALinear) for m in model.modules()):
        raise ValueError('merge the LoRA adapters (et.lora.merge_lora) before switching to the fused kernels')
    count = 0
    sd3 = None
    for mod in model.modules():
        if type(mod) is ETViTAttention:
            mod.__class__ = FastETViTAttention
            count += 1
        elif type(mod).__name__ == 'ETSD3Attention':
            sd3 = sd3 or _sd3_classes()
            if type(mod) is sd3[0]:
                mod.__class__ = sd3[1]
                count += 1
    return count
