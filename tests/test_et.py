"""Self-contained checks of the release (CPU, float64, < 1 min):  python -m pytest tests/test_et.py  (or python tests/test_et.py)."""
import copy
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from et.attention import ETAttention, nat_window                                # noqa: E402
from et.convert import et_state                                                  # noqa: E402
from et.vit import convert_vit, load_et_vit                                      # noqa: E402

torch.set_default_dtype(torch.float64)


class FixedQKV(ETAttention):
    """ET operator on given q, k, v (identity output projection) to test the operator itself."""

    def __init__(self, q, k, v, **kw):
        h, d = q.shape[1], q.shape[-1]
        super().__init__(h * d, h, dtype=torch.float64, **kw)
        self.qkv = (q, k, v)
        self.out_proj = nn.Identity()

    def heads(self, x):
        return self.qkv

    def forward(self, x):
        return self.mix(self.components(x))


def randomize(m, seed=0):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        m.gate.weight.copy_(torch.randn(m.gate.weight.shape, generator=g) * .1)
        m.gain.copy_(torch.rand(m.gain.shape, generator=g) + .5)
        m.readout.add_(torch.randn(m.readout.shape, generator=g) * .1)
        m.key_scale.copy_(torch.rand(m.key_scale.shape, generator=g) + .5)
        m.write.fill_(.1); m.rate.fill_(.05)
    return m


def toy(prefix=1, side=8, h=2, d=8, b=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    n = prefix + side * side
    q, k, v = (torch.randn(b, h, n, d, generator=g) for _ in range(3))
    x = torch.randn(b, n, h * d, generator=g)
    return q, k, v, x


def test_nat_window():
    side, kernel = 7, 3
    w = nat_window(side, kernel)
    for i in range(side * side):
        r, c = divmod(i, side)
        r0, c0 = min(max(r - 1, 0), side - kernel), min(max(c - 1, 0), side - kernel)
        assert sorted(w[i].tolist()) == [(r0 + a) * side + c0 + b for a in range(kernel) for b in range(kernel)]


def test_dense_equals_sparse():
    for prefix in (0, 1, 3):
        for shared in (0, 6):
            for rule in ('global', 'delta'):
                for phi in ('count', 'meank', 'elu'):
                    q, k, v, x = toy(prefix)
                    outs = []
                    for impl in ('dense', 'sparse'):
                        m = randomize(FixedQKV(q, k, v, kernel=3, shared=shared, prefix=prefix, rule=rule, impl=impl))
                        m.mass_phi = phi
                        outs.append(m(x))
                    assert torch.allclose(outs[0], outs[1], atol=1e-12), (prefix, shared, rule, phi)


def test_prop1_exact_decomposition():
    """Softmax = m y^E + (1 - m) y^R with m the exact-set mass (Eq. 1)."""
    q, k, v, x = toy(1)
    m = FixedQKV(q, k, v, kernel=3, shared=4, prefix=1)
    vis = m.visible_mask(q, k)
    lg = q @ k.transpose(-1, -2) / q.shape[-1] ** .5
    full = lg.softmax(-1) @ v
    yE = lg.masked_fill(~vis, float('-inf')).softmax(-1) @ v
    yR = lg.masked_fill(vis, float('-inf')).softmax(-1).nan_to_num(0.) @ v
    mass = (lg.masked_fill(~vis, float('-inf')).logsumexp(-1) - lg.logsumexp(-1)).exp()[..., None]
    assert torch.allclose(full[:, :, 1:], mass[:, :, 1:] * yE[:, :, 1:] + (1 - mass[:, :, 1:]) * yR[:, :, 1:], atol=1e-12)


def test_prop3_constant_and_shift():
    """Equal values -> that constant; values + a -> output + a (Prop. 3), for both rules."""
    for rule in ('global', 'delta'):
        q, k, v, x = toy(1)
        a = torch.randn(q.shape[-1])
        m = randomize(FixedQKV(q, k, v, kernel=3, shared=4, prefix=1, rule=rule))
        y0 = m(x)
        m.qkv = (q, k, v + a)
        y1 = m(x)
        h = q.shape[1]
        assert torch.allclose(y1 - y0, a.repeat(h).expand_as(y0), atol=1e-10)
        m.qkv = (q, k, torch.zeros_like(v) + a)
        assert torch.allclose(m(x), a.repeat(h).expand_as(y0), atol=1e-10)


def tiny_vit(seed=0):
    import timm
    torch.manual_seed(seed)
    model = timm.models.vision_transformer.VisionTransformer(img_size=32, patch_size=4, embed_dim=64, depth=2,
                                                             num_heads=2, num_classes=10)
    return model.double().eval()


def test_calibration_and_roundtrip():
    teacher = tiny_vit()
    g = torch.Generator().manual_seed(1)
    images = torch.randn(48, 3, 32, 32, generator=g)
    for sequential in (False, True):
        for rule in ('global', 'delta'):
            student = copy.deepcopy(teacher)
            ets, reports = convert_vit(student, images, kernel=3, shared=4, rule=rule, microbatch=16,
                                       sequential=sequential, log=lambda s: None)
            for r in reports:
                errs = [e for _, e, ok in r['refine_log'] if ok]
                assert all(b < a for a, b in zip(errs, errs[1:])), 'accepted refinement steps must lower the error'
                assert r['fit_rel_mse'] <= r['init_rel_mse'] < 1
            # save / load round trip reproduces the converted model exactly
            reloaded = load_et_vit(copy.deepcopy(teacher), et_state(student), kernel=3, shared=4, rule=rule)
            with torch.no_grad():
                assert torch.equal(student(images[:4]), reloaded(images[:4]))
    with torch.no_grad():                                        # teacher untouched
        assert torch.equal(teacher(images[:4]), tiny_vit()(images[:4]))


def test_resize_pos_embed():
    """Plain bicubic resampling of the patch position embedding (prefix row kept), model runs at the new size."""
    import torch.nn.functional as F
    from et.vit import resize_pos_embed
    model = tiny_vit()
    pe = model.pos_embed.detach().clone()
    resize_pos_embed(model, 48)
    grid = pe[:, 1:].reshape(1, 8, 8, -1).permute(0, 3, 1, 2)
    ref = F.interpolate(grid, size=(12, 12), mode='bicubic', align_corners=False).permute(0, 2, 3, 1).reshape(1, 144, -1)
    assert torch.equal(model.pos_embed[:, :1], pe[:, :1]) and torch.equal(model.pos_embed[:, 1:], ref)
    with torch.no_grad():
        assert model(torch.randn(2, 3, 48, 48)).shape == (2, 10)


def test_safetensors_roundtrip():
    import tempfile
    from et.convert import load_et_safetensors, save_et_safetensors
    teacher = tiny_vit()
    student = copy.deepcopy(teacher)
    convert_vit(student, torch.randn(16, 3, 32, 32, generator=torch.Generator().manual_seed(1)), kernel=3, shared=4,
                microbatch=16, log=lambda s: None)
    with tempfile.TemporaryDirectory() as tmp:
        save_et_safetensors(student, Path(tmp) / 'et_state.safetensors')
        st = load_et_safetensors(Path(tmp) / 'et_state.safetensors')
    ref = et_state(student)
    assert set(st) == set(ref) and all(torch.equal(st[k], ref[k]) if torch.is_tensor(ref[k]) else st[k] == ref[k]
                                       for k in ref)
    reloaded = load_et_vit(copy.deepcopy(teacher), st, kernel=3, shared=4)
    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        assert torch.equal(student(x), reloaded(x))


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn(); print('ok', name)
