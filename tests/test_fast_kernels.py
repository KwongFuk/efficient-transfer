"""Fused Triton kernels vs the reference ET operator (FP32, CPU through the Triton interpreter).

    TRITON_INTERPRET=1 python tests/test_fast_kernels.py

Random ET modules (random new parameters) are run once with the dense reference implementation and once with
et.fast; the maximum relative error over the outputs must stay below 1e-5. Covers ViT / DiT layers (prefix 0 / 1,
head dim 64 / 72, NAT 3 / 5 / 7, 0 / 3 / 8 shared keys, the three remote-mass proxies) and SD3.5 joint and
image-only attention layers (text prefix with per-head RMSNorm).
"""
import itertools
import os
import sys
from pathlib import Path

assert os.environ.get('TRITON_INTERPRET') == '1', 'run with TRITON_INTERPRET=1'
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

import et.fast as fast
from et.attention import ETViTAttention

fast.INTERPRET = True
torch.set_grad_enabled(False)


def randomize(mod, g):
    mod.gate.weight.copy_(torch.randn(mod.gate.weight.shape, generator=g) * .05)
    mod.gate.bias.copy_(torch.randn(mod.gate.bias.shape, generator=g))
    mod.gain.copy_(torch.rand(mod.gain.shape, generator=g) + .5)
    mod.readout.add_(torch.randn(mod.readout.shape, generator=g) * .2)
    mod.key_scale.copy_((torch.rand(mod.key_scale.shape, generator=g) + .5) * mod.head_dim ** .5)


def rel(a, b):
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def vit_cases():
    from timm.models.vision_transformer import Attention
    worst = 0.
    for (dim, heads), p, ks, s, phi in itertools.product([(128, 2), (144, 2)], [0, 1], [3, 5, 7], [0, 3, 8],
                                                         ['count', 'meank', 'elu']):
        g = torch.Generator().manual_seed(len(str((dim, p, ks, s, phi))) * 7919 + ks * 31 + s)
        base = Attention(dim, num_heads=heads, qkv_bias=True)
        for prm in base.parameters():
            prm.copy_(torch.randn(prm.shape, generator=g) * .08)
        ref = ETViTAttention(base, kernel=ks, shared=s, prefix=p, impl='dense')
        randomize(ref, g)
        ref.mass_phi = phi
        side = 11 if ks < 7 else 12
        x = torch.randn(2, p + side * side, dim, generator=g)
        y_ref = ref(x)
        ref.__class__ = fast.FastETViTAttention
        assert ref._supported(x)
        err = rel(ref(x), y_ref)
        worst = max(worst, err)
        assert err < 1e-5, ('vit', dim, p, ks, s, phi, err)
    return worst


def sd3_cases():
    from diffusers.models.attention_processor import Attention, JointAttnProcessor2_0
    from et.sd35 import ETSD3Attention
    _, Fast = fast._sd3_classes()
    worst = 0.
    for joint, s, phi in itertools.product([True, False], [0, 5], ['count', 'meank', 'elu']):
        g = torch.Generator().manual_seed(1000 + 10 * s + len(phi) + joint)
        attn = Attention(query_dim=128, heads=2, dim_head=64, qk_norm='rms_norm', bias=True, out_bias=True,
                         added_kv_proj_dim=128 if joint else None, context_pre_only=False if joint else None,
                         processor=JointAttnProcessor2_0())
        for prm in attn.parameters():
            prm.copy_(torch.randn(prm.shape, generator=g) * .08)
        text = 6 if joint else 0
        ref = ETSD3Attention(attn, text, kernel=5, shared=s, impl='dense')
        randomize(ref, g)
        ref.mass_phi = phi
        x = torch.randn(2, text + 144, 128, generator=g)
        img_ref, txt_ref = ref.outputs(x)
        ref.__class__ = Fast
        img, txt = ref.outputs(x)
        err = rel(img, img_ref) if txt is None else max(rel(img, img_ref), rel(txt, txt_ref))
        worst = max(worst, err)
        assert err < 1e-5, ('sd3', joint, s, phi, err)
    return worst


if __name__ == '__main__':
    print(f'ViT/DiT: 108 cases passed, worst relative error {vit_cases():.2e}')
    print(f'SD3.5:    12 cases passed, worst relative error {sd3_cases():.2e}')
