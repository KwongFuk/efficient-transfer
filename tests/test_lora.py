"""Self-contained checks of the LoRA recovery code (CPU, float64, about 15 s):  python tests/test_lora.py"""
import copy
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from et.convert import et_state                                                  # noqa: E402
from et.dit import EpochBatches, add_lora_dit, balanced_labels, group_layout     # noqa: E402
from et.lora import LoRALinear, load_lora_state, lora_optimizer, lora_state, merge_lora  # noqa: E402
from et.vit import _sites                                                        # noqa: E402

torch.set_default_dtype(torch.float64)


def converted_vit(seed=0):
    """Tiny timm ViT with ET layers and non-trivial new tensors (same module layout as the DiT blocks)."""
    import timm
    torch.manual_seed(seed)
    teacher = timm.models.vision_transformer.VisionTransformer(img_size=32, patch_size=4, embed_dim=64, depth=2,
                                                               num_heads=2, num_classes=10).double().eval()
    model = copy.deepcopy(teacher)
    t, make, install = _sites(model, 3, 4, 'global', 'dense')
    g = torch.Generator().manual_seed(1)
    for i, attn in enumerate(t):
        et = make(i, attn)
        with torch.no_grad():
            et.gate.weight.copy_(torch.randn(et.gate.weight.shape, generator=g) * .1)
            et.gain.copy_(torch.rand(et.gain.shape, generator=g) + .5)
            et.readout.add_(torch.randn(et.readout.shape, generator=g) * .1)
        install(i, et)
    return model


def test_lora_starts_at_converted_model_and_merges():
    model = converted_vit()
    x = torch.randn(4, 3, 32, 32, generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        before = model(x)
    names = add_lora_dit(model, rank=4, seed=991)
    per_block = 3 * 2 + 3 * 2 + 4                       # qkv (3 pairs), out_proj, fc1, fc2 + gate.{w,b}, gain, readout
    assert len(names) == 2 * per_block, len(names)
    assert all('.updates.' in n or n.split('.attn.')[-1] in ('gate.weight', 'gate.bias', 'gain', 'readout')
               for n in names)
    with torch.no_grad():
        assert torch.equal(model(x), before)           # B = 0: training starts at the converted model
    for m in model.modules():                          # A has orthonormal rows
        if isinstance(m, LoRALinear):
            for u in m.updates:
                assert torch.allclose(u.a @ u.a.T, torch.eye(u.a.shape[0]), atol=1e-12)

    # one update moves the output; the saved trainable state restores it; merging keeps it
    opt = lora_optimizer(model, 1e-2)
    model.train()
    model(x).square().mean().backward()
    opt.step()
    model.eval()
    with torch.no_grad():
        trained = model(x)
    assert not torch.allclose(trained, before)
    state = lora_state(model)
    fresh = converted_vit()
    add_lora_dit(fresh, rank=4, seed=991)
    load_lora_state(fresh, {k: v.double() for k, v in state.items()})
    with torch.no_grad():
        assert torch.allclose(fresh(x), trained, atol=1e-6)        # float32 copy of the trained tensors
    assert merge_lora(model) == 2 * 4
    with torch.no_grad():
        assert torch.allclose(model(x), trained, atol=1e-12)
    assert not any(isinstance(m, LoRALinear) for m in model.modules())
    assert set(et_state(model)) == {k for k in et_state(fresh)}    # merged model saves like a converted one


def test_release_lora_file_roundtrip():
    """Trainer output (save_recovered) -> merge_lora(teacher, file) + load_et_vit == the trained model."""
    import tempfile
    from et.convert import load_et_safetensors
    from et.lora import save_recovered
    from et.vit import load_et_vit
    torch.manual_seed(0)
    model = converted_vit()
    add_lora_dit(model, rank=4, seed=991)
    with torch.no_grad():                               # non-trivial factors, as after training
        for n, p in model.named_parameters():
            if p.requires_grad:
                p.add_(torch.randn(p.shape) * .05)
    x = torch.randn(2, 3, 32, 32, generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        trained = model(x)
    import timm
    torch.manual_seed(0)
    teacher = timm.models.vision_transformer.VisionTransformer(img_size=32, patch_size=4, embed_dim=64, depth=2,
                                                               num_heads=2, num_classes=10).double().eval()
    with tempfile.TemporaryDirectory() as tmp:
        folder = save_recovered(model, tmp)
        from safetensors.torch import load_file
        sd = load_file(str(folder / 'lora.safetensors'))
        assert sd['blocks.0.attn.qkv.lora_A.weight'].shape == (12, 64)          # 3 chunks x rank 4, block diagonal
        assert 'blocks.0.attn.proj.lora_A.weight' in sd                           # teacher name of out_proj
        assert merge_lora(teacher, folder / 'lora.safetensors') == 2 * 4
        load_et_vit(teacher, load_et_safetensors(folder / 'et_state.safetensors'), kernel=3, shared=4)
    with torch.no_grad():
        assert torch.allclose(teacher(x), trained, atol=1e-6)    # factors and ET tensors stored in float32


def test_lora_seed_is_device_and_global_rng_independent():
    a, b = converted_vit(), converted_vit()
    torch.manual_seed(123)
    add_lora_dit(a, rank=4, seed=991)
    torch.manual_seed(456)
    add_lora_dit(b, rank=4, seed=991)
    sa, sb = lora_state(a), lora_state(b)
    assert all(torch.equal(sa[k], sb[k]) for k in sa)


def test_fast_kernels_refuse_unmerged_lora():
    from et.fast import to_fast
    model = converted_vit()
    add_lora_dit(model, rank=4)
    try:
        to_fast(model)
    except ValueError:
        return
    raise AssertionError('to_fast must refuse a model with unmerged LoRA')


def test_sd35_lora_targets():
    try:
        import diffusers
    except ImportError:
        print('skip: diffusers not installed')
        return
    from et.sd35 import add_lora_sd35
    torch.manual_seed(0)
    model = diffusers.SD3Transformer2DModel(
        sample_size=8, patch_size=2, in_channels=2, num_layers=3, attention_head_dim=8, num_attention_heads=2,
        joint_attention_dim=12, caption_projection_dim=16, pooled_projection_dim=8, out_channels=2,
        pos_embed_max_size=4, qk_norm='rms_norm', dual_attention_layers=(0,)).double()
    names = add_lora_sd35(model, rank=2)
    wrapped = [n for n, m in model.named_modules() if isinstance(m, LoRALinear)]
    assert all(n.startswith('transformer_blocks.') for n in wrapped)
    assert 'transformer_blocks.2.attn.add_q_proj' not in wrapped           # context_pre_only block
    assert 'transformer_blocks.1.attn.add_q_proj' in wrapped and 'transformer_blocks.0.attn2.to_q' in wrapped
    assert len(names) == 2 * len(wrapped)
    assert all(not p.requires_grad for n, p in model.named_parameters() if '.updates.' not in n)


def test_sd35_dense_equals_sparse():
    """SD3.5 layers: dense (training) and sparse (sampling) paths agree; gate logits use float32 copies of q, k."""
    try:
        import diffusers
    except ImportError:
        print('skip: diffusers not installed')
        return
    from et.sd35 import ETSD3Attention, ETSD3Processor, sd35_targets
    g = torch.Generator().manual_seed(3)
    x, c, p = torch.randn(2, 2, 12, 12, generator=g), torch.randn(2, 5, 12, generator=g), torch.randn(2, 8, generator=g)
    outs = []
    for impl in ('dense', 'sparse'):
        torch.manual_seed(5)
        model = diffusers.SD3Transformer2DModel(
            sample_size=12, patch_size=2, in_channels=2, num_layers=24, attention_head_dim=8, num_attention_heads=2,
            joint_attention_dim=12, caption_projection_dim=16, pooled_projection_dim=8, out_channels=2,
            pos_embed_max_size=6, qk_norm='rms_norm', dual_attention_layers=tuple(range(13))).double().eval()
        r = torch.Generator().manual_seed(1)
        for i, (_, attn) in enumerate(sd35_targets(model)):
            et = ETSD3Attention(attn, 5, 3, 4, 'global', impl).double()
            with torch.no_grad():
                et.gate.weight.copy_(torch.randn(et.gate.weight.shape, generator=r) * .1)
                et.gain.copy_(torch.rand(et.gain.shape, generator=r) + .5)
                et.readout.add_(torch.randn(et.readout.shape, generator=r) * .1)
            et.mass_phi = ('count', 'meank', 'elu')[i % 3]
            attn.set_processor(ETSD3Processor(et))
        with torch.no_grad():
            outs.append(model(hidden_states=x, timestep=torch.tensor([10., 700.]), encoder_hidden_states=c,
                              pooled_projections=p, return_dict=False)[0])
    assert float((outs[0] - outs[1]).abs().max() / outs[0].abs().max()) < 1e-6


def test_dit_batches_and_sampling_layout():
    batches = list(EpochBatches(10, 4, 0, 3, seed=0))
    assert [len(b) for b in batches] == [4, 4, 2]
    assert sorted(i for b in batches for i, _ in b) == list(range(10))
    assert [d for b in batches for _, d in b] == list(range(10))
    assert list(EpochBatches(10, 4, 1, 3, seed=0)) == batches[1:]           # resume = same order
    labels = balanced_labels(3000, 9301432)
    assert np.bincount(labels).tolist() == [3] * 1000
    groups = group_layout(50000)
    assert len(groups) == 3125 and groups[1]['seed'] == 9301432 and sum(g['count'] for g in groups) == 50000


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn(); print('ok', name)
