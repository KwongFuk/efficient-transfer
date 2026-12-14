"""Released ET weights load through the release helpers (CPU, no teacher weights needed).

    ET_WEIGHTS=/path/to/ET python tests/test_release_weights.py            # the Hugging Face folder
    ET_WEIGHTS=... DIT_REPO=/path/to/DiT python tests/test_release_weights.py

Every check skips when its folder (or, for DiT, the official DiT code) is absent. The models are built with their
architecture only (random or uninitialized weights): the checks cover file format, key sets, shapes, bit-exact
loading and the LoRA merge, not output quality.
  - et_state.safetensors equals et_state.pt (when shipped), loads with no missing / unexpected module, and
    et_state(model) after loading reproduces the file bit-exactly;
  - lora.safetensors has exactly the layout written by et.lora.save_lora_safetensors for add_lora_dit /
    add_lora_sd35 (names, shapes, DiT qkv as one block-diagonal rank-24 pair) and merges as W + B @ A;
  - deit_s: the model loaded from the .safetensors file and from the .pt file give identical outputs;
  - deit_b384/res768: the position embedding is resampled to 768 (48 x 48 grid) before loading.
"""
import copy
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from et.convert import et_state, load_et_safetensors                             # noqa: E402
from et.lora import LoRALinear, merge_lora                                       # noqa: E402

W = Path(os.environ['ET_WEIGHTS']) if os.environ.get('ET_WEIGHTS') else None
DIT = os.environ.get('DIT_REPO')
SD35_CONFIG = dict(dual_attention_layers=tuple(range(13)), attention_head_dim=64, caption_projection_dim=1536,
                   in_channels=16, joint_attention_dim=4096, num_attention_heads=24, num_layers=24, out_channels=16,
                   patch_size=2, pooled_projection_dim=2048, pos_embed_max_size=384, qk_norm='rms_norm',
                   sample_size=128)
torch.set_grad_enabled(False)


def folder(rel):
    if W is None:
        return None
    f = W / rel
    return f if (f / 'et_state.safetensors').exists() else None


def skip(why):
    print('  skip:', why)
    return 'skipped'


def same(a, b):
    return torch.equal(a, b) if isinstance(a, torch.Tensor) else a == b


def check_state(model, path):
    """File -> model -> et_state round trip; .safetensors == .pt."""
    st = load_et_safetensors(path / 'et_state.safetensors')
    if (path / 'et_state.pt').exists():
        pt = torch.load(path / 'et_state.pt', map_location='cpu', weights_only=True)
        assert set(pt) == set(st) and all(same(pt[k], st[k]) for k in st), 'safetensors and .pt differ'
    back = et_state(model)
    assert set(back) == set(st), (sorted(set(back) ^ set(st)))[:4]
    assert all(same(back[k], st[k]) for k in st), 'loaded state differs from the file'
    return st


def check_lora(model_with_lora, path, expect):
    """File layout == trainer layout (names / shapes); returns the file names."""
    from safetensors.torch import load_file
    sd = load_file(str(path / 'lora.safetensors'))
    ref = {}                                                    # names / shapes of lora_factors(model_with_lora)
    for name, mod in model_with_lora.named_modules():
        if isinstance(mod, LoRALinear):
            r = sum(u.a.shape[0] for u in mod.updates)
            name = name[:-len('out_proj')] + 'proj' if name.endswith('.attn.out_proj') else name
            ref[name + '.lora_A.weight'], ref[name + '.lora_B.weight'] = (r, mod.in_features), (mod.out_features, r)
    assert set(sd) == set(ref), (sorted(set(sd) ^ set(ref)))[:4]
    assert all(tuple(sd[k].shape) == ref[k] for k in sd), 'LoRA shapes differ from the trainer layout'
    assert len(sd) == 2 * expect, len(sd)
    return sd


# ----------------------------------------------------------------------------------------------- classification
def vit(name, size=None):
    import timm
    from et.vit import resize_pos_embed
    torch.manual_seed(0)
    model = timm.create_model(name, pretrained=False).eval()
    if size:
        resize_pos_embed(model, size)
    return model


def test_deit_s():
    f = folder('deit_s')
    if f is None:
        return skip('deit_s not found (set ET_WEIGHTS)')
    from et.vit import load_et_vit
    teacher = vit('deit_small_patch16_224')
    a = load_et_vit(copy.deepcopy(teacher), load_et_safetensors(f / 'et_state.safetensors'), 7, 32, 'global').eval()
    b = load_et_vit(copy.deepcopy(teacher), torch.load(f / 'et_state.pt', map_location='cpu', weights_only=True),
                    7, 32, 'global').eval()
    check_state(a, f)
    x = torch.randn(2, 3, 224, 224, generator=torch.Generator().manual_seed(1))
    assert torch.equal(a(x), b(x))
    print('  deit_s: 12 layers, safetensors == .pt, identical outputs')


def test_deit_b():
    f = folder('deit_b')
    if f is None:
        return skip('deit_b not found')
    from et.vit import load_et_vit
    m = load_et_vit(vit('deit_base_patch16_224'), load_et_safetensors(f / 'et_state.safetensors'), 7, 32, 'global')
    check_state(m, f)
    print('  deit_b: ok')


def test_deit_b384_res768():
    f = folder('deit_b384/res768')
    if f is None:
        return skip('deit_b384/res768 not found')
    from et.vit import load_et_vit
    m = vit('deit_base_patch16_384', 768)
    assert m.pos_embed.shape[1] == 1 + 48 * 48
    load_et_vit(m, load_et_safetensors(f / 'et_state.safetensors'), 7, 142, 'global').eval()
    check_state(m, f)
    with torch.no_grad():
        y = m(torch.randn(1, 3, 768, 768, generator=torch.Generator().manual_seed(1)))
    assert y.shape == (1, 1000) and torch.isfinite(y).all()
    print('  deit_b384/res768: 48x48 grid, 142 shared keys, forward ok')


# ----------------------------------------------------------------------------------------------- DiT
def dit_model():
    sys.path.insert(0, DIT)
    from models import DiT_models
    with torch.device('meta'):
        m = DiT_models['DiT-XL/2'](input_size=32, num_classes=1000)
    m = m.to_empty(device='cpu')
    g = torch.Generator().manual_seed(0)
    for p in m.parameters():
        p.copy_(torch.randn(p.shape, generator=g) * .02)
    return m.eval()


def dit_case(tag, lora):
    f = folder(f'dit_xl2/{tag}')
    if f is None:
        return skip(f'dit_xl2/{tag} not found')
    if not DIT:
        return skip('DIT_REPO not set')
    from et.dit import add_lora_dit, load_et_dit
    model = dit_model()
    if lora:
        with torch.device('meta'):
            from models import DiT_models
            shaped = DiT_models['DiT-XL/2'](input_size=32, num_classes=1000)
        add_lora_dit(shaped)                                   # trainer layout (teacher names: attn.proj)
        sd = check_lora(shaped, f, 112)
        del shaped
        probe = ['blocks.0.attn.qkv', 'blocks.27.mlp.fc2']
        before = {n: model.get_submodule(n).weight.clone() for n in probe}
        assert merge_lora(model, f / 'lora.safetensors') == 112
        for n in probe:
            exp = before[n] + sd[n + '.lora_B.weight'] @ sd[n + '.lora_A.weight']
            assert torch.allclose(model.get_submodule(n).weight, exp, atol=1e-6)
        qkv_b = sd['blocks.0.attn.qkv.lora_B.weight']
        assert qkv_b.shape == (3456, 24) and not qkv_b[:1152, 8:].any(), 'qkv B must be block diagonal'
    load_et_dit(model, load_et_safetensors(f / 'et_state.safetensors'), 7, 32, 'global')
    check_state(model, f)
    print(f'  dit_xl2/{tag}: 28 layers' + (', 112 LoRA linears merged' if lora else ''))


def test_dit_et_0updates():
    return dit_case('et_0updates', False)


def test_dit_et_lora250():
    return dit_case('et_lora250', True)


def test_dit_et_lora1000():
    return dit_case('et_lora1000', True)


# ----------------------------------------------------------------------------------------------- SD3.5
def sd35_model():
    from diffusers import SD3Transformer2DModel
    with torch.device('meta'):
        m = SD3Transformer2DModel(**SD35_CONFIG)
    return m.to_empty(device='cpu').to(torch.bfloat16).eval()


def sd35_case(tag, lora):
    f = folder(f'sd35_medium/{tag}')
    if f is None:
        return skip(f'sd35_medium/{tag} not found')
    try:
        import diffusers  # noqa: F401
    except ImportError:
        return skip('diffusers not installed')
    from et.sd35 import add_lora_sd35, load_et_sd35
    model = sd35_model()
    if lora:
        with torch.device('meta'):
            from diffusers import SD3Transformer2DModel
            shaped = SD3Transformer2DModel(**SD35_CONFIG)
        add_lora_sd35(shaped)
        sd = check_lora(shaped, f, 336)
        del shaped
        n = 'transformer_blocks.5.ff.net.2'
        before = model.get_submodule(n).weight.float().clone()
        assert merge_lora(model, f / 'lora.safetensors') == 336
        exp = (before + sd[n + '.lora_B.weight'] @ sd[n + '.lora_A.weight']).to(torch.bfloat16)
        assert torch.equal(model.get_submodule(n).weight, exp)
        assert not any(isinstance(m, LoRALinear) for m in model.modules())
    load_et_sd35(model, load_et_safetensors(f / 'et_state.safetensors'), kernel=7, shared=32, rule='global')
    check_state(model, f)
    print(f'  sd35_medium/{tag}: 18 modules' + (', 336 LoRA linears merged' if lora else ''))


def test_sd35_et_0updates():
    return sd35_case('et_0updates', False)


def test_sd35_et_lora800():
    return sd35_case('et_lora800', True)


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            r = fn()
            print('ok' if r is None else r, name, flush=True)
