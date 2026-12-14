"""Fused ET attention for ViT / DiT layers (rule 'global'), 6 launches per layer.

Input: the packed projection y = x [W_qkv; W_gate] of shape [B, N, 3C + H (+pad)], tokens ordered as
p prefix tokens (CLS) followed by a row-major side x side patch grid. Per layer:
  GEMM      y = x [W_qkv; W_gate]                                                       (caller)
  _colsum   partial FP32 column sums of q, k, v over the patch tokens
  _state6   key / query means from the column sums, then per token tile the partial global state
            S = sum_j kc_j v_j^T, z = sum_j kc_j (kc: centered, L2-normalized key), phi sums ('elu' gate) and the
            shared-key score k_j . mean(q) (rounded to the model dtype, as the reference)
  _final    per (batch, head): S, z, value / key / phi totals, and the top-M shared keys by a 32-pass radix select
            (ties -> smallest positions)
  _et6      per (8 x 8 query tile, batch, head): one online softmax over the clamped NAT window, the prefix keys and
            the shared keys outside the window; exact remote mean (total - window - outside shared keys); global
            read q S / q z; gain, readout and mass gate; plus one program per (batch, head) for the prefix rows'
            full softmax
  GEMM      W_o                                                                                 (caller)
Head dims are padded to DP = next_power_of_2(D) lanes and masked (DiT: 72 -> 128).
"""
import math

import torch
import triton
import triton.language as tl

from .common import _gate_feature, _online, _prec


@triton.jit
def _colsum_kernel(y, s_yb, s_yn, psum, L, NS, TPS, P: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
                   DP: tl.constexpr, C: tl.constexpr, BT: tl.constexpr):
    """psum[(bh * NS + sp), j, :] = sum over tokens of tiles [sp TPS, (sp + 1) TPS) of q / k / v (j = 0 / 1 / 2)."""
    bh, sp = tl.program_id(0), tl.program_id(1)
    b, h = bh // H, bh % H
    d = tl.arange(0, DP)
    dm = d < D
    sq = tl.zeros([DP], dtype=tl.float32)
    sk = tl.zeros([DP], dtype=tl.float32)
    sv = tl.zeros([DP], dtype=tl.float32)
    for i in range(TPS):
        t = (sp * TPS + i) * BT + tl.arange(0, BT)
        m2 = (t < L)[:, None] & dm[None, :]
        row = y + b * s_yb + (P + t)[:, None] * s_yn + h * D + d[None, :]
        sq += tl.sum(tl.load(row, mask=m2, other=0.).to(tl.float32), 0)
        sk += tl.sum(tl.load(row + C, mask=m2, other=0.).to(tl.float32), 0)
        sv += tl.sum(tl.load(row + 2 * C, mask=m2, other=0.).to(tl.float32), 0)
    o = (bh * NS + sp) * 3 * D
    tl.store(psum + o + d, sq, mask=dm)
    tl.store(psum + o + D + d, sk, mask=dm)
    tl.store(psum + o + 2 * D + d, sv, mask=dm)


@triton.jit
def _state6_kernel(y, s_yb, s_yn, psum, pv, pz, pphi, score, L, NS, TPS, phiscale, read, mass, vtot, gtot, sidx, M,
                   P: tl.constexpr, H: tl.constexpr, D: tl.constexpr, DP: tl.constexpr, C: tl.constexpr,
                   BT: tl.constexpr, IEEE: tl.constexpr, PHI: tl.constexpr, SINK: tl.constexpr, GATE: tl.constexpr,
                   BL: tl.constexpr):
    """Partial global state over the tile range (key mean from the column-sum partials); SINK: also the shared-key
    score k_j . mean_i(q_i) of every patch token of the range."""
    bh, sp = tl.program_id(0), tl.program_id(1)
    b, h = bh // H, bh % H
    d = tl.arange(0, DP)
    dm = d < D
    ks = tl.zeros([DP], dtype=tl.float32)
    qs = tl.zeros([DP], dtype=tl.float32)
    for i in range(NS):
        o = (bh * NS + i) * 3 * D
        qs += tl.load(psum + o + d, mask=dm, other=0.)
        ks += tl.load(psum + o + D + d, mask=dm, other=0.)
    km = ks / L
    qm = qs / L
    if SINK:                                                             # reference rule: mean(q) in the model dtype
        qm = qm.to(y.dtype.element_ty).to(tl.float32)
    acc = tl.zeros([DP, DP], dtype=tl.float32)
    zs = tl.zeros([DP], dtype=tl.float32)
    ph = tl.zeros([DP], dtype=tl.float32)
    for i in range(TPS):
        t = (sp * TPS + i) * BT + tl.arange(0, BT)
        tm = t < L
        m2 = tm[:, None] & dm[None, :]
        row = y + b * s_yb + (P + t)[:, None] * s_yn
        k = tl.load(row + C + h * D + d[None, :], mask=m2, other=0.).to(tl.float32)
        v = tl.load(row + 2 * C + h * D + d[None, :], mask=m2, other=0.)
        if SINK:                                                         # FP32 accumulate, rounded to the model dtype
            sc = tl.sum(k * qm[None, :], 1).to(y.dtype.element_ty).to(tl.float32)
            tl.store(score + bh * L + t, sc, mask=tm)
        kc = tl.where(dm[None, :], k - km[None, :], 0.)
        kc = kc / tl.maximum(tl.sqrt(tl.sum(kc * kc, 1)), 1e-12)[:, None]
        kc = tl.where(tm[:, None], kc, 0.)
        if IEEE:
            acc += tl.dot(tl.trans(kc), v.to(tl.float32), input_precision='ieee')
        else:
            acc += tl.dot(tl.trans(kc.to(v.dtype)), v)
        zs += tl.sum(kc, 0)
        if PHI:
            z = k * phiscale
            f = tl.where(z > 0., z, tl.exp(z) - 1.) + 1.
            ph += tl.sum(tl.where(m2, f, 0.), 0)
    o = bh * NS + sp
    tl.store(pv + (o * D + d)[:, None] * D + d[None, :], acc, mask=dm[:, None] & dm[None, :])
    tl.store(pz + o * D + d, zs, mask=dm)
    if PHI:
        tl.store(pphi + o * D + d, ph, mask=dm)


@triton.jit
def _final_kernel(psum, pv, pz, pphi, score, read, mass, vtot, gtot, sidx, L, NS, M, H: tl.constexpr,
                  D: tl.constexpr, DP: tl.constexpr, GATE: tl.constexpr, BL: tl.constexpr, SINK: tl.constexpr):
    _finish(tl.program_id(0), psum, pv, pz, pphi, score, read, mass, vtot, gtot, sidx, L, NS, M, D, DP, GATE, BL, SINK)


@triton.jit
def _finish(bh, psum, pv, pz, pphi, score, read, mass, vtot, gtot, sidx, L, NS, M, D: tl.constexpr,
            DP: tl.constexpr, GATE: tl.constexpr, BL: tl.constexpr, SINK: tl.constexpr):
    """Per (batch, head): S, z from the partials; value total; gate total (key total for meank, phi total for elu);
    top-M shared keys of score (radix select, ties -> smallest positions; written in position order)."""
    d = tl.arange(0, DP)
    dm = d < D
    m2 = dm[:, None] & dm[None, :]
    s = tl.zeros([DP, DP], dtype=tl.float32)
    z = tl.zeros([DP], dtype=tl.float32)
    ph = tl.zeros([DP], dtype=tl.float32)
    vt = tl.zeros([DP], dtype=tl.float32)
    kt = tl.zeros([DP], dtype=tl.float32)
    for i in range(NS):
        o = bh * NS + i
        s += tl.load(pv + (o * D + d)[:, None] * D + d[None, :], mask=m2, other=0.)
        z += tl.load(pz + o * D + d, mask=dm, other=0.)
        if GATE == 3:
            ph += tl.load(pphi + o * D + d, mask=dm, other=0.)
        vt += tl.load(psum + o * 3 * D + 2 * D + d, mask=dm, other=0.)
        if GATE == 2:
            kt += tl.load(psum + o * 3 * D + D + d, mask=dm, other=0.)
    tl.store(read + (bh * D + d)[:, None] * D + d[None, :], s, mask=m2)
    tl.store(mass + bh * D + d, z, mask=dm)
    tl.store(vtot + bh * D + d, vt, mask=dm)
    if GATE == 2:
        tl.store(gtot + bh * D + d, kt, mask=dm)
    if GATE == 3:
        tl.store(gtot + bh * D + d, ph, mask=dm)
    if SINK:
        # radix select (32 counting passes, independent of M): K = M-th largest key, then all keys > K plus the
        # smallest positions among keys == K, written in position order.
        j = tl.arange(0, BL)
        jm = j < L
        bits = tl.load(score + bh * L + j, mask=jm, other=0.).to(tl.int32, bitcast=True)
        key = (bits ^ ((bits >> 31) & 0x7FFFFFFF)).to(tl.int64)       # signed order == float order
        key = tl.where(jm, key, -2147483649)                            # padding below every finite / inf score
        lo = tl.full((), -2147483648, tl.int64)
        hi = tl.full((), 2147483647, tl.int64)
        for _ in range(32):
            mid = (lo + hi + 1) >> 1
            take = tl.sum((key >= mid).to(tl.int32), 0) >= M
            lo = tl.where(take, mid, lo)
            hi = tl.where(take, hi, mid - 1)
        gt = key > lo
        eq = key == lo
        need = M - tl.sum(gt.to(tl.int32), 0)
        sel = gt | (eq & (tl.cumsum(eq.to(tl.int32), 0) <= need))
        pos = tl.cumsum(sel.to(tl.int32), 0) - 1
        tl.store(sidx + bh * M + pos, j.to(tl.int32), mask=sel)


@triton.jit
def _prefix_rows(y, s_yb, s_yn, qscale, ctx, b, h, N, P: tl.constexpr, PB: tl.constexpr, D: tl.constexpr,
                 DP: tl.constexpr, C: tl.constexpr, BK: tl.constexpr, PREC: tl.constexpr):
    """Full softmax of the P prefix queries over all N keys online over BK-key blocks."""
    i = tl.arange(0, PB)
    im = i < P
    d = tl.arange(0, DP)
    dm = d < D
    q = tl.load(y + b * s_yb + i[:, None] * s_yn + h * D + d[None, :], mask=im[:, None] & dm[None, :], other=0.)
    mr = tl.full([PB], -float('inf'), tl.float32)
    lr = tl.zeros([PB], dtype=tl.float32)
    acc = tl.zeros([PB, DP], dtype=tl.float32)
    for j0 in range(0, N, BK):
        j = j0 + tl.arange(0, BK)
        jm = j < N
        krow = y + b * s_yb + j[:, None] * s_yn + h * D + d[None, :]
        km2 = jm[:, None] & dm[None, :]
        kk = tl.load(krow + C, mask=km2, other=0.)
        vv = tl.load(krow + 2 * C, mask=km2, other=0.)
        s = tl.dot(q, tl.trans(kk), input_precision=PREC) * qscale
        s = tl.where(jm[None, :], s, -float('inf'))
        mr, lr, acc = _online(s, vv, mr, lr, acc, PREC)
    out = acc / tl.maximum(lr, 1e-30)[:, None]
    tl.store(ctx + b * N * C + i[:, None] * C + h * D + d[None, :], out.to(ctx.dtype.element_ty),
             mask=im[:, None] & dm[None, :])


@triton.jit
def _tile6(y, s_yb, s_yn, qscale, phiscale, sidx, read, mass, vtot, gtot, gain, readout, kscale, ctx,
                     B, L, S, M, NTC,
                     NADD: tl.constexpr, P: tl.constexpr, H: tl.constexpr, D: tl.constexpr, DP: tl.constexpr,
                     VP: tl.constexpr, C: tl.constexpr, KS: tl.constexpr, TR: tl.constexpr, TC: tl.constexpr,
                     KW: tl.constexpr, AB: tl.constexpr, PREC: tl.constexpr, PREC_F: tl.constexpr,
                     GATE: tl.constexpr, CENTER: tl.constexpr, R: tl.constexpr):
    """Patch rows of one 8 x 8 query tile; R NAT key rows per window-loop step (R * KW keys per dot)."""
    BQ: tl.constexpr = TR * TC
    pid_t, pid_bh = tl.program_id(0), tl.program_id(1)
    b, h = pid_bh // H, pid_bh % H
    tr, tc = pid_t // NTC, pid_t % NTC
    i = tl.arange(0, BQ)
    r = tr * TR + i // TC
    cq = tc * TC + i % TC
    tm = (r < S) & (cq < S)
    t = tl.where(tm, r * S + cq, 0)
    d = tl.arange(0, DP)
    dm = d < D
    m2 = tm[:, None] & dm[None, :]
    q = tl.load(y + b * s_yb + (P + t)[:, None] * s_yn + h * D + d[None, :], mask=m2, other=0.)
    half: tl.constexpr = KS // 2
    r0 = tl.minimum(tl.maximum(r - half, 0), S - KS)                    # clamped (inward-shifted) NAT window
    c0 = tl.minimum(tl.maximum(cq - half, 0), S - KS)
    mr = tl.full([BQ], -float('inf'), tl.float32)
    lr = tl.zeros([BQ], dtype=tl.float32)
    acc = tl.zeros([BQ, DP], dtype=tl.float32)
    xv = tl.zeros([BQ, DP], dtype=tl.float32)                           # excluded value sum (window + outside sinks)
    xg = tl.zeros([BQ, DP], dtype=tl.float32)                           # excluded gate-feature sum (meank / elu)
    nso = tl.zeros([BQ], dtype=tl.float32)                              # shared keys outside the window
    # ---------------- NAT window: union of the tile's windows, one key row at a time
    if KS > 0:
        rl = tl.minimum(tr * TR + TR - 1, S - 1)
        krlo = tl.minimum(tl.maximum(tr * TR - half, 0), S - KS)
        krhi = tl.minimum(tl.maximum(rl - half, 0), S - KS) + KS
        kclo = tl.minimum(tl.maximum(tc * TC - half, 0), S - KS)
        jj = tl.arange(0, R * KW)
        rofs = jj // KW
        cols = kclo + jj % KW
        cv = cols < S
        incol = (cols[None, :] >= c0[:, None]) & (cols[None, :] < c0[:, None] + KS) & cv[None, :]
        for kr0 in range(krlo, krhi, R):
            kr = kr0 + rofs
            kv = cv & (kr < krhi)
            kmask = kv[:, None] & dm[None, :]
            krow = y + b * s_yb + (P + kr * S + cols)[:, None] * s_yn + h * D + d[None, :]
            kk = tl.load(krow + C, mask=kmask, other=0.)
            vv = tl.load(krow + 2 * C, mask=kmask, other=0.)
            s = tl.dot(q, tl.trans(kk), input_precision=PREC) * qscale
            inw = incol & kv[None, :] & (kr[None, :] >= r0[:, None]) & (kr[None, :] < r0[:, None] + KS)
            s = tl.where(inw, s, -float('inf'))
            mr, lr, acc = _online(s, vv, mr, lr, acc, PREC)
            xv += tl.dot(tl.where(inw, 1., 0.).to(vv.dtype), vv, input_precision=PREC)   # float mask: bool operands crash Triton 3.2
            if GATE >= 2:
                xg += tl.dot(tl.where(inw, 1., 0.), _gate_feature(kk, phiscale, GATE), input_precision=PREC_F)
    # ---------------- additional keys: prefix tokens, then shared keys outside the query's window
    if NADD > 0:
        for j0 in tl.static_range(0, NADD, AB):
            j = j0 + tl.arange(0, AB)
            jv = j < NADD
            is_sink = (j >= P) & jv
            pos = tl.load(sidx + (b * H + h) * M + (j - P), mask=is_sink, other=0)
            rs, cs = pos // S, pos % S
            dup = (rs[None, :] >= r0[:, None]) & (rs[None, :] < r0[:, None] + KS) & \
                  (cs[None, :] >= c0[:, None]) & (cs[None, :] < c0[:, None] + KS) & is_sink[None, :]
            nodup = dup.to(tl.int32) == 0                              # (not ~dup: unsupported by the interpreter)
            tok = tl.where(is_sink, P + pos, tl.where(jv, j, 0))
            arow = y + b * s_yb + tok[:, None] * s_yn + h * D + d[None, :]
            amask = jv[:, None] & dm[None, :]
            ka = tl.load(arow + C, mask=amask, other=0.)
            va = tl.load(arow + 2 * C, mask=amask, other=0.)
            s2 = tl.dot(q, tl.trans(ka), input_precision=PREC) * qscale
            s2 = tl.where(jv[None, :] & nodup, s2, -float('inf'))
            mr, lr, acc = _online(s2, va, mr, lr, acc, PREC)
            out = is_sink[None, :] & nodup                               # shared keys outside the window
            xv += tl.dot(tl.where(out, 1., 0.).to(va.dtype), va, input_precision=PREC)
            nso += tl.sum(tl.where(out, 1., 0.), 1)
            if GATE >= 2:
                xg += tl.dot(tl.where(out, 1., 0.), _gate_feature(ka, phiscale, GATE), input_precision=PREC_F)
    lse_e = tl.where(lr > 0, mr + tl.log(tl.maximum(lr, 1e-30)), -float('inf'))
    loc = acc / tl.maximum(lr, 1e-30)[:, None]
    # ---------------- far branch: global state read
    qg = q.to(tl.float32) * (tl.load(kscale + h) * qscale)
    sv = tl.load(read + ((b * H + h) * D + d)[:, None] * D + d[None, :], mask=dm[:, None] & dm[None, :], other=0.)
    rd = tl.dot(qg, sv, input_precision=PREC_F)
    r1 = tl.sum(qg * tl.load(mass + (b * H + h) * D + d, mask=dm, other=0.)[None, :], 1)
    ms = tl.zeros([BQ], dtype=tl.float32) + L
    ms = tl.maximum(ms, 1e-12)
    ov, o1c = rd / ms[:, None], r1 / ms
    # ---------------- exact remote mean: patches outside the window and the shared keys
    cnt = tl.maximum(L - KS * KS - nso, 1.)
    tot = tl.load(vtot + (b * H + h) * D + d, mask=dm, other=0.)
    mean = (tot[None, :] - xv) / cnt[:, None]
    far = mean + tl.load(gain + h) * (ov - o1c[:, None] * mean)
    rr = tl.arange(0, DP)
    R = tl.load(readout + (h * D + rr)[:, None] * D + d[None, :], mask=(rr < D)[:, None] & dm[None, :], other=0.)
    if CENTER:
        far = mean + tl.dot(far - mean, R, input_precision=PREC_F)
    else:
        far = tl.dot(far, R, input_precision=PREC_F)
    gl = tl.load(y + b * s_yb + (P + t) * s_yn + 3 * C + h, mask=tm, other=0.).to(tl.float32)
    if GATE > 0:
        lphi = tl.log(cnt)
        if GATE >= 2:
            gsum = tl.load(gtot + (b * H + h) * D + d, mask=dm, other=0.)[None, :] - xg
            qf = q.to(tl.float32)
            if GATE == 2:
                lphi = lphi + tl.sum(qf * gsum, 1) / cnt * qscale
            else:
                z = qf * phiscale                                       # q d^-1/4
                fq = tl.where(z > 0., z, tl.exp(z) - 1.) + 1.
                fq = tl.where(dm[None, :], fq, 0.)
                lphi = tl.log(tl.maximum(tl.sum(fq * gsum, 1), 1e-30))
        gl = lse_e - lphi - gl
    gate = 1. / (1. + tl.exp(-gl))
    body = gate[:, None] * loc + (1. - gate[:, None]) * far
    tl.store(ctx + b * (L + P) * C + (P + t)[:, None] * C + h * D + d[None, :], body.to(ctx.dtype.element_ty), mask=m2)


@triton.jit
def _et6_kernel(y, s_yb, s_yn, qscale, phiscale, sidx, read, mass, vtot, gtot, gain, readout, kscale, ctx,
                B, L, S, M, NTC, NT, N,
                NADD: tl.constexpr, P: tl.constexpr, H: tl.constexpr, D: tl.constexpr, DP: tl.constexpr,
                VP: tl.constexpr, C: tl.constexpr, KS: tl.constexpr, TR: tl.constexpr, TC: tl.constexpr,
                KW: tl.constexpr, AB: tl.constexpr, PREC: tl.constexpr, PREC_F: tl.constexpr,
                GATE: tl.constexpr, CENTER: tl.constexpr, PB: tl.constexpr, BK: tl.constexpr, R: tl.constexpr):
    pid_t, pid_bh = tl.program_id(0), tl.program_id(1)
    if pid_t >= NT:                                                      # only launched when P > 0
        _prefix_rows(y, s_yb, s_yn, qscale, ctx, pid_bh // H, pid_bh % H, N, P, PB, D, DP, C, BK, PREC)
    else:
        _tile6(y, s_yb, s_yn, qscale, phiscale, sidx, read, mass, vtot, gtot, gain, readout, kscale, ctx,
               B, L, S, M, NTC, NADD, P, H, D, DP, VP, C, KS, TR, TC, KW, AB, PREC, PREC_F, GATE, CENTER, R)


ROWS_PER_ITER = 1                                                        # R = 2 within 0.6% on A100, R = 4 slower


def fused_context6(y, *, b, n, c, p, h, d, ks, m, gate_code, center, key_scale, gain, readout, ctx=None, tile=8,
                   state_programs=264, warps=None, rows_per_iter=None):
    """Full pre-projection context [B, N, C] (prefix and patch rows) from the packed y; rule 'global'.
    key_scale [H], gain [H], readout [H, D, D] must already be contiguous FP32."""
    dev, dt = y.device, y.dtype
    if rows_per_iter is None:
        rows_per_iter = ROWS_PER_ITER
    L = n - p
    S = math.isqrt(L)
    assert S * S == L and S >= ks and 16 <= d <= 128 and m <= L
    dp = max(16, triton.next_power_of_2(d))
    vp = -(d + 1) % 16 + d + 1
    phiscale = d ** -0.25
    bt = 64
    nt = triton.cdiv(L, bt)
    ns = max(1, min(nt, triton.cdiv(state_programs, b * h)))
    tps = triton.cdiv(nt, ns)
    ns = triton.cdiv(nt, tps)
    f32 = dict(device=dev, dtype=torch.float32)
    psum = torch.empty(b * h, ns, 3, d, **f32)
    pv = torch.empty(b * h, ns, d, d, **f32)
    pz = torch.empty(b * h, ns, d, **f32)
    pphi = torch.empty(b * h, ns, d, **f32) if gate_code == 3 else pz
    score = torch.empty(b * h, L, **f32) if m else pz
    read = torch.empty(b * h, d, d, **f32)
    mass = torch.empty(b * h, d, **f32)
    vtot = torch.empty(b * h, d, **f32)
    gtot = torch.empty(b * h, d, **f32) if gate_code in (2, 3) else vtot
    sidx = torch.empty(b * h, max(m, 1), device=dev, dtype=torch.int32)
    nw = 4 if dp <= 64 else 8
    bl = triton.next_power_of_2(L)
    _colsum_kernel[(b * h, ns)](y, y.stride(0), y.stride(1), psum, L, ns, tps, P=p, H=h, D=d, DP=dp, C=c, BT=bt,
                                num_warps=4)
    _state6_kernel[(b * h, ns)](y, y.stride(0), y.stride(1), psum, pv, pz, pphi, score, L, ns, tps, phiscale,
                                read, mass, vtot, gtot, sidx, m, P=p, H=h, D=d, DP=dp, C=c, BT=bt,
                                IEEE=dt == torch.float32, PHI=gate_code == 3, SINK=m > 0, GATE=gate_code, BL=bl,
                                num_warps=nw)
    _final_kernel[(b * h,)](psum, pv, pz, pphi, score, read, mass, vtot, gtot, sidx, L, ns, m, H=h, D=d, DP=dp,
                            GATE=gate_code, BL=bl, SINK=m > 0, num_warps=4 if bl <= 4096 else 8)
    if ctx is None:
        ctx = torch.empty(b, n, c, device=dev, dtype=dt)
    nadd = p + m
    ab = 64 if (nadd > 32 and dp <= 64) else 32
    tr = tc = tile
    kw = max(16, triton.next_power_of_2(tc + ks - 1)) if ks else 16
    ntc = triton.cdiv(S, tc)
    ntile = triton.cdiv(S, tr) * ntc
    pb = max(16, triton.next_power_of_2(max(p, 1)))
    bk = 64 if dp <= 64 else 32
    prec, precf = _prec(dt)
    rows_per_iter = max(1, min(rows_per_iter, 4096 // (kw * dp)))      # R * KW * DP <= 4096 (shared memory)
    _et6_kernel[(ntile + (1 if p else 0), b * h)](
        y, y.stride(0), y.stride(1), d ** -0.5, phiscale, sidx, read, mass, vtot, gtot, gain, readout, key_scale, ctx,
        b, L, S, max(m, 1), ntc, ntile, n, NADD=nadd, P=p, H=h, D=d, DP=dp, VP=vp, C=c, KS=ks, TR=tr, TC=tc, KW=kw,
        AB=ab, PREC=prec, PREC_F=precf, GATE=gate_code, CENTER=center, PB=pb, BK=bk, R=rows_per_iter,
        num_warps=warps or (4 if dp <= 64 else 8))
    return ctx
