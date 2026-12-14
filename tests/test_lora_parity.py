"""LoRA recovery of this release vs. the reference implementation that produced the paper's LoRA runs (CPU).

    ET_REFERENCE_CODE=/path/to/reference DIT_REPO=/path/to/DiT python tests/test_lora_parity.py

ET_REFERENCE_CODE is the root of the reference code base (package et5/), DIT_REPO a clone of the official DiT
repository (models.py, diffusion/). Tests whose inputs are missing are skipped. On tiny random models with
non-trivial ET tensors, both implementations are built from the same teacher, converted, given LoRA with the recipe's
seeds and trained for three updates with the same global RNG seed; the losses, the LoRA initialization and every
trainable tensor after training are compared.

  DiT  : float64 (DiT's timestep embedding is cast to float64 in both models), tolerance 1e-12
  SD3.5: float64 tiny SD3 transformer with gradient checkpointing, tolerance 1e-10
  BF16 : CPU BF16 autocast forward of both implementations (float32 weights) agree within BF16 rounding
  data : DiT training images (ADM crop, flip, draw order) and SD3.5 image loading, bit-identical
"""
import copy
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
REF = os.environ.get('ET_REFERENCE_CODE')
DIT = os.environ.get('DIT_REPO')
if REF:
    sys.path.insert(1, REF)
if DIT:
    sys.path.insert(2, DIT)

from et.attention import ETViTAttention                                          # noqa: E402
from et import dit as et_dit                                                     # noqa: E402
from et.lora import lora_optimizer                                               # noqa: E402

PHIS = ('count', 'meank', 'elu')
METHOD = dict(rule='global', gate_mode='mass', readout_mode='centered', mass_phi_candidates=list(PHIS))


def skip(why):
    print('skip:', why)
    return 'skipped'


def randomize_ref(m, g, dtype):
    """Non-trivial new tensors (research names) on a reference ET module."""
    with torch.no_grad():
        m.gate_s.weight.copy_(torch.randn(m.gate_s.weight.shape, generator=g, dtype=dtype) * .1)
        m.gate_s.bias.copy_(torch.randn(m.gate_s.bias.shape, generator=g, dtype=dtype))
        m.gain.copy_(torch.rand(m.gain.shape, generator=g, dtype=dtype) + .5)
        m.readout.add_(torch.randn(m.readout.shape, generator=g, dtype=dtype) * .1)
        m.key_scale.copy_((torch.rand(m.key_scale.shape, generator=g, dtype=dtype) + .5) * m.head_dim ** .5)


def copy_new_tensors(ref, rel):
    with torch.no_grad():
        rel.gate.weight.copy_(ref.gate_s.weight); rel.gate.bias.copy_(ref.gate_s.bias)
        rel.gain.copy_(ref.gain); rel.readout.copy_(ref.readout); rel.key_scale.copy_(ref.key_scale)
    rel.mass_phi = ref.mass_phi


def release_name(name):
    return name.replace('.gate_s.', '.gate.').replace('.attn.proj.updates.', '.attn.out_proj.updates.')


def compare_trainable(ref_model, rel_model, atol):
    ref = {release_name(n): p for n, p in ref_model.named_parameters() if p.requires_grad}
    rel = {n: p for n, p in rel_model.named_parameters() if p.requires_grad}
    assert set(ref) == set(rel), (sorted(set(ref) ^ set(rel)))[:6]
    worst = max(float((ref[n] - rel[n]).abs().max()) for n in rel)
    assert worst <= atol, worst
    return len(rel), worst


# ----------------------------------------------------------------------------------------------------------- DiT
def tiny_dit(dtype):
    from models import DiT, TimestepEmbedder
    if not getattr(TimestepEmbedder, '_cast', False):     # the official embedding is hard-coded float32
        emb = TimestepEmbedder.timestep_embedding
        TimestepEmbedder.timestep_embedding = staticmethod(
            lambda t, dim, max_period=10000: emb(t, dim, max_period).to(torch.get_default_dtype()))
        TimestepEmbedder._cast = True
    torch.manual_seed(0)
    m = DiT(input_size=12, patch_size=2, in_channels=4, hidden_size=48, depth=3, num_heads=4, num_classes=10)
    with torch.no_grad():                                     # zero-initialized adaLN / head would hide the backward
        for b in m.blocks:
            b.adaLN_modulation[-1].weight.normal_(0, .05)
        m.final_layer.adaLN_modulation[-1].weight.normal_(0, .05)
        m.final_layer.linear.weight.normal_(0, .05)
    return m.to(dtype)


def dit_pair(dtype, rank):
    """(reference model, release model), both converted and with LoRA, in train mode."""
    from et5.adapters import AdaptedLinear, inject_adapters
    from et5.gdn_nat_vit import GdnNatAttention, freeze_unread_rates
    if not hasattr(AdaptedLinear, 'weight'):                 # dtype lookup of the reference output projection
        AdaptedLinear.weight = property(lambda self: self.base.weight)
    from et5.method_contract import configure_method
    from et5.unified_dit_lora import NEW
    teacher = tiny_dit(dtype)
    ref, rel = copy.deepcopy(teacher), copy.deepcopy(teacher)
    g = torch.Generator().manual_seed(1)
    for i, (rb, eb) in enumerate(zip(ref.blocks, rel.blocks)):
        ra = configure_method(GdnNatAttention(rb.attn, kernel=3, prefix=0, sinks=4), METHOD)
        ra.mass_phi = PHIS[i % 3]
        randomize_ref(ra, g, dtype)
        ea = ETViTAttention(eb.attn, 3, 4, 0, 'global', 'dense')
        copy_new_tensors(ra, ea)
        rb.attn, eb.attn = ra, ea
    # reference recipe (unified_dit_lora.train): LoRA seed + 991, trainable = LoRA + new mixer tensors
    keys = set(inject_adapters(ref, 'lora', rank, 0 + 991)['adapter_keys'])
    for n, p in ref.named_parameters():
        p.requires_grad_(n in keys or ('.attn.' in n and n.split('.attn.', 1)[1].startswith(NEW)))
    freeze_unread_rates(ref)
    et_dit.add_lora_dit(rel, rank, 0 + et_dit.LORA_SEED_OFFSET)
    return ref.train(), rel.train()


def test_dit_forward_matches():
    if not (REF and DIT):
        return skip('ET_REFERENCE_CODE and DIT_REPO not set')
    torch.set_default_dtype(torch.float64)
    try:
        ref, rel = dit_pair(torch.float64, 4)
        ref.eval(); rel.eval()
        g = torch.Generator().manual_seed(2)
        x, t, y = torch.randn(3, 4, 12, 12, generator=g), torch.tensor([3, 500, 999]), torch.tensor([1, 2, 10])
        with torch.no_grad():
            err = float((ref(x, t, y) - rel(x, t, y)).abs().max())
        assert err < 1e-12, err
        print(f'  DiT forward max |diff| {err:.2e}')
    finally:
        torch.set_default_dtype(torch.float32)


def test_dit_lora_training_matches():
    """Three LoRA updates (global batch 8, micro-batch 4, class dropout active) give the same losses and tensors."""
    if not (REF and DIT):
        return skip('ET_REFERENCE_CODE and DIT_REPO not set')
    from diffusion import create_diffusion
    torch.set_default_dtype(torch.float64)
    try:
        ref, rel = dit_pair(torch.float64, 4)
        n, worst = compare_trainable(ref, rel, 0.)                       # identical LoRA initialization
        print(f'  DiT trainable tensors: {n}, identical at initialization')
        diffusion = create_diffusion(timestep_respacing='')
        g = torch.Generator().manual_seed(3)
        z = torch.randn(3, 8, 4, 12, 12, generator=g)                   # 3 updates x global batch 8 (VAE latents)
        y = torch.randint(0, 10, (3, 8), generator=g)
        lr, micro = 1e-3, 4

        # reference: the update loop of unified_dit_lora.train (CPU, no autocast)
        params = [p for p in ref.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0., foreach=False)
        et_dit.seed_all(0 + 1729)
        ref_losses = []
        for s in range(3):
            t = torch.randint(0, diffusion.num_timesteps, (8,))
            opt.zero_grad(set_to_none=True)
            value = 0.
            for lo in range(0, 8, micro):
                sl = slice(lo, lo + micro)
                pred = lambda xx, tt, **kw: ref(xx, tt, **kw).float()
                loss = diffusion.training_losses(pred, z[s][sl], t[sl], dict(y=y[s][sl]))['loss'].mean() * micro / 8
                loss.backward(); value += float(loss.detach())
            assert all(p.grad is not None for p in params)
            opt.step(); ref_losses.append(value)

        # release
        params = [p for p in rel.parameters() if p.requires_grad]
        opt = lora_optimizer(rel, lr)
        et_dit.seed_all(0 + et_dit.TRAIN_SEED_OFFSET)
        rel_losses = []
        for s in range(3):
            t = torch.randint(0, diffusion.num_timesteps, (8,))
            rel_losses.append(et_dit.lora_step(rel, diffusion, opt, params, z[s], y[s], t, micro))

        loss_err = max(abs(u - v) for u, v in zip(ref_losses, rel_losses))
        assert loss_err < 1e-12, (ref_losses, rel_losses)
        n, worst = compare_trainable(ref, rel, 1e-12)                   # float64 rounding only
        print(f'  DiT losses {["%.10f" % v for v in rel_losses]} (max |diff| {loss_err:.1e}); '
              f'{n} trained tensors, max |diff| {worst:.1e}')
    finally:
        torch.set_default_dtype(torch.float32)


def test_dit_bf16_autocast_close():
    """Same forward under CPU BF16 autocast (casting structure of the training forward)."""
    if not (REF and DIT):
        return skip('ET_REFERENCE_CODE and DIT_REPO not set')
    ref, rel = dit_pair(torch.float32, 4)
    ref.eval(); rel.eval()
    g = torch.Generator().manual_seed(2)
    x, t, y = torch.randn(3, 4, 12, 12, generator=g), torch.tensor([3, 500, 999]), torch.tensor([1, 2, 10])
    with torch.no_grad():
        exact = ref(x, t, y)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            a, b = ref(x, t, y).float(), rel(x, t, y).float()
    impl = float((a - b).norm() / exact.norm())
    rounding = float((a - exact).norm() / exact.norm())
    assert impl <= max(2 * rounding, 1e-3), (impl, rounding)
    print(f'  DiT BF16 autocast: release vs reference {impl:.2e} (BF16 rounding of the reference itself {rounding:.2e})')


def test_dit_training_data_matches():
    """ADM crop + flip of each draw and the one-pass batch order equal the reference data pipeline."""
    if not REF:
        return skip('ET_REFERENCE_CODE not set')
    from PIL import Image
    from et5.dit_training import DiffusionImages
    from et5.unified_dit_lora import EpochBatches as RefBatches
    with tempfile.TemporaryDirectory() as tmp:
        rng = np.random.default_rng(0)
        records = []
        for i, (w, h) in enumerate([(640, 480), (300, 520), (256, 256), (1100, 700), (513, 777)]):
            path = Path(tmp) / f'{i}.JPEG'
            Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8)).save(path, quality=90)
            records.append((str(path), i % 3))
        manifest = Path(tmp) / 'train.jsonl'
        manifest.write_text(''.join(json.dumps(dict(path=p, label=l)) + '\n' for p, l in records))
        ref_data = DiffusionImages(str(manifest), seed=0, training=True)
        rel_data = et_dit.TrainImages(records, seed=0)
        ref_batches = list(RefBatches(len(records), 2, 0, 3, 0))
        rel_batches = list(et_dit.EpochBatches(len(records), 2, 0, 3, 0))
        assert ref_batches == rel_batches and len(rel_batches[-1]) == 1     # last partial batch kept
        for batch in rel_batches:
            for key in batch:
                a, la, _, _ = ref_data[key]
                b, lb = rel_data[key]
                assert la == lb and torch.equal(a, b), key
    print('  DiT data: crops, flips and batch order identical')


# ----------------------------------------------------------------------------------------------------------- SD3.5
CTX = 5


def tiny_sd3(dtype):
    import diffusers
    torch.manual_seed(5)
    return diffusers.SD3Transformer2DModel(
        sample_size=12, patch_size=2, in_channels=2, num_layers=24, attention_head_dim=8, num_attention_heads=2,
        joint_attention_dim=12, caption_projection_dim=16, pooled_projection_dim=8, out_channels=2,
        pos_embed_max_size=6, qk_norm='rms_norm', dual_attention_layers=tuple(range(13))).to(dtype)


def sd3_pair(rank, dtype=torch.float64):
    from et5 import sd35_gdn_run
    from et5.gdn_nat_vit import freeze_unread_rates
    from et5.sd35 import inject_sd35_adapters, replacement_targets
    from et5.sd35_gdn import SD35GdnProcessor
    from et.sd35 import ETSD3Attention, ETSD3Processor, add_lora_sd35, sd35_targets
    sd35_gdn_run.TEXT_TOKENS = CTX
    teacher = tiny_sd3(dtype)
    ref, rel = copy.deepcopy(teacher), copy.deepcopy(teacher)
    gcfg = dict(gdn=dict(kernel=3, sinks=4, chunk=64, fast=False, **METHOD))
    g = torch.Generator().manual_seed(1)
    rel_targets = dict(sd35_targets(rel))
    for i, (name, attn) in enumerate(replacement_targets(ref)):
        m = sd35_gdn_run.build_module(attn, gcfg).to(dtype)
        m.mass_phi = PHIS[i % 3]
        randomize_ref(m, g, dtype)
        attn.set_processor(SD35GdnProcessor(m))
        target = rel_targets[name]
        e = ETSD3Attention(target, CTX, 3, 4, 'global', 'dense').to(dtype)
        copy_new_tensors(m, e)
        target.set_processor(ETSD3Processor(e))
    inject_sd35_adapters(ref, 'lora', rank, 117)
    freeze_unread_rates(ref)
    add_lora_sd35(rel, rank, 117)
    for m in (ref, rel):
        m.train(); m.enable_gradient_checkpointing()
    return ref, rel


def sd3_inputs(n, seed, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    return tuple(torch.randn(*shape, generator=g, dtype=dtype) for shape in
                 ((n, 2, 12, 12), (n, CTX, 12), (n, 8)))


def test_sd35_lora_training_matches():
    """Three updates (global batch 4, micro-batch 2, clipping at 1.0) on a tiny SD3 transformer."""
    if not REF:
        return skip('ET_REFERENCE_CODE not set')
    torch.set_default_dtype(torch.float64)
    try:
        _sd35_training()
    finally:
        torch.set_default_dtype(torch.float32)


def _sd35_training():
    import diffusers
    from et5.sd35_training import flow_inputs as ref_flow_inputs, optimizer_for, update
    from et import sd35 as et_sd35
    ref, rel = sd3_pair(2)
    n, _ = compare_trainable(ref, rel, 0.)
    print(f'  SD3.5 trainable tensors: {n}, identical at initialization')
    sched = diffusers.FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=3.)
    cfg = dict(training=dict(learning_rate=1e-3, weight_decay=1e-4, betas=[.9, .999], epsilon=1e-8, max_grad_norm=1.))
    batches = [sd3_inputs(4, 10 + s) for s in range(3)]
    t0 = sd3_inputs(2, 99)
    with torch.no_grad():
        ref.eval(); rel.eval()
        tt = torch.tensor([10., 700.], dtype=torch.float64)
        a = ref(hidden_states=t0[0], timestep=tt, encoder_hidden_states=t0[1], pooled_projections=t0[2], return_dict=False)[0]
        b = rel(hidden_states=t0[0], timestep=tt, encoder_hidden_states=t0[1], pooled_projections=t0[2], return_dict=False)[0]
        ref.train(); rel.train()
    fwd = float((a - b).abs().max() / a.abs().max())
    assert fwd < 1e-12, fwd

    opt, _ = optimizer_for(ref, cfg)
    et_dit.seed_all(0 + 1729)
    ref_losses = []
    for z, c, p in batches:
        x, t, target, _ = ref_flow_inputs(z, sched)
        ref_losses.append(update(ref, opt, x.double(), t.double(), target, c, p, 2, cfg, 'cpu')['loss'])

    opt = lora_optimizer(rel, 1e-3, 1e-4, (.9, .999), 1e-8, split_groups=True)
    et_dit.seed_all(0 + et_sd35.TRAIN_SEED_OFFSET)
    rel_losses = []
    for z, c, p in batches:
        x, t, target = et_sd35.flow_inputs(z, sched)
        rel_losses.append(et_sd35.lora_step(rel, opt, x.double(), t.double(), target, c, p, 2, 1.0)[0])

    loss_err = max(abs(u - v) / abs(u) for u, v in zip(ref_losses, rel_losses))
    assert loss_err < 1e-10, (ref_losses, rel_losses)
    ref_t = {release_name(k): v for k, v in ref.named_parameters() if v.requires_grad}
    rel_t = dict((k, v) for k, v in rel.named_parameters() if v.requires_grad)
    rel_err = max(float((ref_t[k] - rel_t[k]).norm() / ref_t[k].norm().clamp_min(1e-12)) for k in rel_t)
    assert rel_err < 1e-10, rel_err
    print(f'  SD3.5 forward rel {fwd:.1e}; losses rel {loss_err:.1e}; {len(rel_t)} trained tensors, '
          f'max relative L2 diff {rel_err:.1e}')


def test_sd35_bf16_autocast_close():
    """Same forward under CPU BF16 autocast (float32 weights, the casting structure of the training forward)."""
    if not REF:
        return skip('ET_REFERENCE_CODE not set')
    ref, rel = sd3_pair(2, torch.float32)
    ref.eval(); rel.eval()
    x, c, p = sd3_inputs(2, 99, torch.float32)
    kw = dict(hidden_states=x, timestep=torch.tensor([10., 700.]), encoder_hidden_states=c, pooled_projections=p,
              return_dict=False)
    with torch.no_grad():
        exact = ref(**kw)[0]
        with torch.autocast('cpu', dtype=torch.bfloat16):
            a, b = ref(**kw)[0].float(), rel(**kw)[0].float()
    impl = float((a - b).norm() / exact.norm())
    rounding = float((a - exact).norm() / exact.norm())
    assert impl <= max(2 * rounding, 1e-3), (impl, rounding)
    print(f'  SD3.5 BF16 autocast: release vs reference {impl:.2e} (BF16 rounding of the reference itself {rounding:.2e})')


def test_sd35_image_loading_matches():
    if not REF:
        return skip('ET_REFERENCE_CODE not set')
    import hashlib
    from PIL import Image
    from et5.sd35_training import Images
    from et import sd35 as et_sd35
    with tempfile.TemporaryDirectory() as tmp:
        rng = np.random.default_rng(1)
        rows = []
        for i, (w, h) in enumerate([(96, 64), (50, 90), (64, 64)]):
            path = Path(tmp) / f'{i}.png'
            Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8)).save(path)
            rows.append(dict(id=str(i), image=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                             caption=f'caption {i}'))
        manifest = Path(tmp) / 'train.jsonl'
        manifest.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        import et5.sd35_training as st
        st.sha256_file = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
        cfg = dict(training=dict(resolution=48), data=dict(train_manifest=str(manifest),
                                                           train_sha256=st.sha256_file(manifest)))
        images, prompts, ids = Images(cfg).batch(0, 3)
        mine = torch.stack([et_sd35.load_image(r, 48) for r in et_sd35.read_rows(manifest)])
        assert torch.equal(images, mine) and prompts == [r['caption'] for r in rows]
    print('  SD3.5 data: image loading identical')


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            r = fn()
            print('ok' if r is None else r, name)
