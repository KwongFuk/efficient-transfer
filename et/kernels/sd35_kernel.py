"""Fused ET attention for the image rows of SD3.5 attention layers (rule 'global').

Input: the packed y [B, N, 3C + H (+pad)] (q / k already RMS-normalized), text rows 0..P-1, image rows P..N-1 on a
row-major side x side grid. Per layer:
  _colsum   partial FP32 column sums of q / k / v over the image tokens
  _state    partial global state S = sum kc v^T, z = sum kc, phi sums ('elu' gate), and the shared-key score
            k_j . mean(q) rounded to the model dtype as the reference
  _final    per (batch, head): S, z, totals from the partials; top-M shared keys by a radix select over the scores
            (read in chunks of CH so that 16384 tokens do not live in registers; ties -> smallest positions)
  _et6s     per (8 x 8 query tile, batch, head): one online softmax over the NAT window (R key rows per step), all
            text keys and the shared keys outside the window; text-key blocks without shared keys skip the shared-key
            bookkeeping (compile time); the 'meank' gate reuses the excluded raw scores; image rows are written to a
            contiguous [B, L, C] buffer that goes straight into W_o
Text rows (full softmax over all keys) use SDPA in the caller.
"""
import math

import torch
import triton
import triton.language as tl

from .common import _gate_feature, _online, _prec


@triton.jit
def _colsum_kernel(y, s_yb, s_yn, psum, L, NS, TPS, P: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
                   DP: tl.constexpr, C: tl.constexpr, BT: tl.constexpr):
    """psum[(bh * NS + sp), j, :] = sum over the image tokens of tiles [sp TPS, (sp + 1) TPS) of q / k / v."""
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
def _state_kernel(y, s_yb, s_yn, psum, pv, pz, pphi, score, L, NS, TPS, phiscale, P: tl.constexpr, H: tl.constexpr,
                  D: tl.constexpr, DP: tl.constexpr, C: tl.constexpr, BT: tl.constexpr, IEEE: tl.constexpr,
                  PHI: tl.constexpr, SINK: tl.constexpr):
    """Key / query means from the column-sum partials; per token tile the partial S, z, phi sums (PHI) and the
    shared-key score in the model dtype (SINK)."""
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
        if SINK:                                                         # FP32 accumulate, rounded to the model dtype
            sc = tl.sum(k * qm[None, :], 1).to(y.dtype.element_ty).to(tl.float32)
            tl.store(score + bh * L + t, sc, mask=tm)
        v = tl.load(row + 2 * C + h * D + d[None, :], mask=m2, other=0.)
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
def _final_kernel(psum, pv, pz, pphi, score, read, mass, vtot, gtot, sidx, L, NS, M, D: tl.constexpr,
                  DP: tl.constexpr, GATE: tl.constexpr, SINK: tl.constexpr, CH: tl.constexpr,
                  NCH: tl.constexpr):
    """Per (batch, head): S, z, value total, gate total (key total for meank, phi total for elu); top-M shared
    keys by radix select (32 counting passes over the score row in CH chunks; ties -> smallest positions)."""
    bh = tl.program_id(0)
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
        lo = tl.full((), -2147483648, tl.int64)
        hi = tl.full((), 2147483647, tl.int64)
        for _ in range(32):
            mid = (lo + hi + 1) >> 1
            cnt = tl.full((), 0, tl.int32)
            for c in range(NCH):
                j = c * CH + tl.arange(0, CH)
                jm = j < L
                bits = tl.load(score + bh * L + j, mask=jm, other=0.).to(tl.int32, bitcast=True)
                key = (bits ^ ((bits >> 31) & 0x7FFFFFFF)).to(tl.int64)   # signed order == float order
                key = tl.where(jm, key, -2147483649)                       # padding below every score
                cnt += tl.sum((key >= mid).to(tl.int32), 0)
            take = cnt >= M
            lo = tl.where(take, mid, lo)
            hi = tl.where(take, hi, mid - 1)
        ngt = tl.full((), 0, tl.int32)
        for c in range(NCH):
            j = c * CH + tl.arange(0, CH)
            jm = j < L
            bits = tl.load(score + bh * L + j, mask=jm, other=0.).to(tl.int32, bitcast=True)
            key = (bits ^ ((bits >> 31) & 0x7FFFFFFF)).to(tl.int64)
            key = tl.where(jm, key, -2147483649)
            ngt += tl.sum((key > lo).to(tl.int32), 0)
        need = M - ngt                                                   # keys == K to take, smallest positions first
        base = tl.full((), 0, tl.int32)
        eqs = tl.full((), 0, tl.int32)
        for c in range(NCH):
            j = c * CH + tl.arange(0, CH)
            jm = j < L
            bits = tl.load(score + bh * L + j, mask=jm, other=0.).to(tl.int32, bitcast=True)
            key = (bits ^ ((bits >> 31) & 0x7FFFFFFF)).to(tl.int64)
            key = tl.where(jm, key, -2147483649)
            gt = key > lo
            eq = key == lo
            sel = gt | (eq & ((tl.cumsum(eq.to(tl.int32), 0) + eqs) <= need))
            pos = tl.cumsum(sel.to(tl.int32), 0) - 1 + base
            tl.store(sidx + bh * M + pos, j.to(tl.int32), mask=sel)
            base += tl.sum(sel.to(tl.int32), 0)
            eqs += tl.sum(eq.to(tl.int32), 0)


@triton.jit
def _et6s_kernel(y, s_yb, s_yn, qscale, phiscale, sidx, read, mass, vtot, gtot, gain, readout, kscale, out, s_ob, s_on,
                 B, L, S, M, NTC,
                 NADD: tl.constexpr, P: tl.constexpr, H: tl.constexpr, D: tl.constexpr, DP: tl.constexpr,
                 VP: tl.constexpr, C: tl.constexpr, KS: tl.constexpr, TR: tl.constexpr, TC: tl.constexpr,
                 KW: tl.constexpr, AB: tl.constexpr, PREC: tl.constexpr, PREC_F: tl.constexpr,
                 GATE: tl.constexpr, CENTER: tl.constexpr, R: tl.constexpr):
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
    xg = tl.zeros([BQ, DP], dtype=tl.float32)                           # excluded phi(key) sum ('elu' gate only)
    sx = tl.zeros([BQ], dtype=tl.float32)                               # excluded raw scores ('meank' gate only)
    nso = tl.zeros([BQ], dtype=tl.float32)                              # shared keys outside the window
    # ---------------- NAT window: union of the tile's windows, R key rows per step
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
            if GATE == 2:
                sx += tl.sum(tl.where(inw, s, 0.), 1)
            s = tl.where(inw, s, -float('inf'))
            mr, lr, acc = _online(s, vv, mr, lr, acc, PREC)
            xv += tl.dot(tl.where(inw, 1., 0.).to(vv.dtype), vv, input_precision=PREC)
            if GATE == 3:
                xg += tl.dot(tl.where(inw, 1., 0.), _gate_feature(kk, phiscale, GATE), input_precision=PREC_F)
    # ---------------- additional keys: text tokens, then shared keys outside the query's window
    if NADD > 0:
        for j0 in tl.static_range(0, NADD, AB):
            if j0 + AB <= P:                                             # text keys only (compile-time)
                j = j0 + tl.arange(0, AB)
                arow = y + b * s_yb + j[:, None] * s_yn + h * D + d[None, :]
                ka = tl.load(arow + C, mask=dm[None, :], other=0.)
                va = tl.load(arow + 2 * C, mask=dm[None, :], other=0.)
                s2 = tl.dot(q, tl.trans(ka), input_precision=PREC) * qscale
                mr, lr, acc = _online(s2, va, mr, lr, acc, PREC)
            else:
                j = j0 + tl.arange(0, AB)
                jv = j < NADD
                is_sink = (j >= P) & jv
                pos = tl.load(sidx + (b * H + h) * M + (j - P), mask=is_sink, other=0)
                rs, cs = pos // S, pos % S
                dup = (rs[None, :] >= r0[:, None]) & (rs[None, :] < r0[:, None] + KS) & \
                      (cs[None, :] >= c0[:, None]) & (cs[None, :] < c0[:, None] + KS) & is_sink[None, :]
                nodup = dup.to(tl.int32) == 0
                tok = tl.where(is_sink, P + pos, tl.where(jv, j, 0))
                arow = y + b * s_yb + tok[:, None] * s_yn + h * D + d[None, :]
                amask = jv[:, None] & dm[None, :]
                ka = tl.load(arow + C, mask=amask, other=0.)
                va = tl.load(arow + 2 * C, mask=amask, other=0.)
                s2 = tl.dot(q, tl.trans(ka), input_precision=PREC) * qscale
                s2 = tl.where(jv[None, :] & nodup, s2, -float('inf'))
                mr, lr, acc = _online(s2, va, mr, lr, acc, PREC)
                outk = is_sink[None, :] & nodup                          # shared keys outside the window
                xv += tl.dot(tl.where(outk, 1., 0.).to(va.dtype), va, input_precision=PREC)
                nso += tl.sum(tl.where(outk, 1., 0.), 1)
                if GATE == 2:
                    sx += tl.sum(tl.where(outk, s2, 0.), 1)
                if GATE == 3:
                    xg += tl.dot(tl.where(outk, 1., 0.), _gate_feature(ka, phiscale, GATE), input_precision=PREC_F)
    lse_e = tl.where(lr > 0, mr + tl.log(tl.maximum(lr, 1e-30)), -float('inf'))
    loc = acc / tl.maximum(lr, 1e-30)[:, None]
    # ---------------- exact remote mean: patches outside the window and the shared keys
    cnt = tl.maximum(L - KS * KS - nso, 1.)
    tot = tl.load(vtot + (b * H + h) * D + d, mask=dm, other=0.)
    mean = (tot[None, :] - xv) / cnt[:, None]
    # ---------------- gate (independent of the far read)
    gl = tl.load(y + b * s_yb + (P + t) * s_yn + 3 * C + h, mask=tm, other=0.).to(tl.float32)
    if GATE > 0:
        lphi = tl.log(cnt)
        if GATE == 2:                                                    # q . (key total - excluded keys) / cnt
            kt = tl.load(gtot + (b * H + h) * D + d, mask=dm, other=0.)
            lphi = lphi + (tl.sum(q.to(tl.float32) * kt[None, :], 1) * qscale - sx) / cnt
        if GATE == 3:
            gsum = tl.load(gtot + (b * H + h) * D + d, mask=dm, other=0.)[None, :] - xg
            z = q.to(tl.float32) * phiscale                              # q d^-1/4
            fq = tl.where(z > 0., z, tl.exp(z) - 1.) + 1.
            fq = tl.where(dm[None, :], fq, 0.)
            lphi = tl.log(tl.maximum(tl.sum(fq * gsum, 1), 1e-30))
        gl = lse_e - lphi - gl
    gate = 1. / (1. + tl.exp(-gl))
    gloc = gate[:, None] * loc
    qg = q.to(tl.float32) * (tl.load(kscale + h) * qscale)                      # global state read
    sv = tl.load(read + ((b * H + h) * D + d)[:, None] * D + d[None, :], mask=dm[:, None] & dm[None, :], other=0.)
    rd = tl.dot(qg, sv, input_precision=PREC_F)
    r1 = tl.sum(qg * tl.load(mass + (b * H + h) * D + d, mask=dm, other=0.)[None, :], 1)
    ms = tl.zeros([BQ], dtype=tl.float32) + L
    far = _far_mix(rd, r1, ms, mean, gain, readout, h, d, dm, D, DP, PREC_F, CENTER)
    body = gloc + (1. - gate[:, None]) * far
    tl.store(out + b * s_ob + t[:, None] * s_on + h * D + d[None, :], body.to(out.dtype.element_ty), mask=m2)


@triton.jit
def _far_mix(rd, r1, ms, mean, gain, readout, h, d, dm, D: tl.constexpr, DP: tl.constexpr, PREC_F: tl.constexpr,
             CENTER: tl.constexpr):
    """far = mean + gain (o - o1 mean) through the readout ('full' | 'centered')."""
    ms = tl.maximum(ms, 1e-12)
    ov, o1c = rd / ms[:, None], r1 / ms
    far = mean + tl.load(gain + h) * (ov - o1c[:, None] * mean)
    rr = tl.arange(0, DP)
    Rm = tl.load(readout + (h * D + rr)[:, None] * D + d[None, :], mask=(rr < D)[:, None] & dm[None, :], other=0.)
    if CENTER:
        far = mean + tl.dot(far - mean, Rm, input_precision=PREC_F)
    else:
        far = tl.dot(far, Rm, input_precision=PREC_F)
    return far


def prep6(y, *, b, n, c, p, h, d, m, gate_code, state_programs=264, radix_chunk=4096):
    """colsum -> state / scores -> final (totals, Global S / z, top-M). Returns the dict the fused launch reads."""
    dev, dt = y.device, y.dtype
    L = n - p
    dp = max(16, triton.next_power_of_2(d))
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
    pphi = torch.empty(b * h, ns, d, **f32) if gate_code == 3 else psum
    score = torch.empty(b * h, L, **f32) if m else psum
    vtot = torch.empty(b * h, d, **f32)
    gtot = torch.empty(b * h, d, **f32) if gate_code in (2, 3) else vtot
    sidx = torch.empty(b * h, max(m, 1), device=dev, dtype=torch.int32)
    read = torch.empty(b * h, d, d, **f32)
    mass = torch.empty(b * h, d, **f32)
    nw = 4 if dp <= 64 else 8
    ch = min(radix_chunk, triton.next_power_of_2(L))
    _colsum_kernel[(b * h, ns)](y, y.stride(0), y.stride(1), psum, L, ns, tps, P=p, H=h, D=d, DP=dp, C=c, BT=bt,
                                num_warps=4)
    _state_kernel[(b * h, ns)](y, y.stride(0), y.stride(1), psum, pv, pz, pphi, score, L, ns, tps, phiscale,
                               P=p, H=h, D=d, DP=dp, C=c, BT=bt, IEEE=dt == torch.float32, PHI=gate_code == 3,
                               SINK=m > 0, num_warps=nw)
    _final_kernel[(b * h,)](psum, pv, pz, pphi, score, read, mass, vtot, gtot, sidx, L, ns, m, D=d, DP=dp,
                            GATE=gate_code, SINK=m > 0, CH=ch, NCH=triton.cdiv(L, ch),
                            num_warps=4 if ch <= 2048 else 8)
    return dict(sidx=sidx, vtot=vtot, gtot=gtot, read=read, mass=mass)


def fused6(y, pre, *, b, n, c, p, h, d, ks, m, gate_code, center, key_scale, gain, readout, out=None, tile=8, rows=2,
           warps=None, stages=None):
    """The fused exact-set launch: image rows of the pre-projection context into out [B, L, C] (allocated if None)."""
    dev, dt = y.device, y.dtype
    L = n - p
    S = math.isqrt(L)
    assert S * S == L and S >= ks and 16 <= d <= 128 and m <= L
    dp = max(16, triton.next_power_of_2(d))
    vp = -(d + 1) % 16 + d + 1
    if out is None:
        out = torch.empty(b, L, c, device=dev, dtype=dt)
    assert out.stride(2) == 1
    nadd = p + m
    ab = 64 if (nadd > 32 and dp <= 64) else 32
    tr = tc = tile
    kw = max(16, triton.next_power_of_2(tc + ks - 1)) if ks else 16
    ntc = triton.cdiv(S, tc)
    ntile = triton.cdiv(S, tr) * ntc
    prec, precf = _prec(dt)
    rows = max(1, min(rows, 4096 // (kw * dp)))                          # R * KW * DP <= 4096 (shared memory)
    extra = dict(num_stages=stages) if stages else {}
    gain, readout = gain.detach().float().contiguous(), readout.detach().float().contiguous()
    _et6s_kernel[(ntile, b * h)](
        y, y.stride(0), y.stride(1), d ** -0.5, d ** -0.25, pre['sidx'], pre['read'], pre['mass'], pre['vtot'],
        pre['gtot'], gain, readout, key_scale.detach().float().contiguous(), out, out.stride(0), out.stride(1),
        b, L, S, max(m, 1), ntc, NADD=nadd, P=p, H=h, D=d, DP=dp, VP=vp, C=c, KS=ks, TR=tr, TC=tc, KW=kw, AB=ab,
        PREC=prec, PREC_F=precf, GATE=gate_code, CENTER=center, R=rows, num_warps=warps or (4 if dp <= 64 else 8),
        **extra)
    return out


def context6(y, *, b, n, c, p, h, d, ks, m, gate_code, center, key_scale, gain, readout, out=None, tile=8, rows=2,
             warps=None, stages=None, state_programs=264, radix_chunk=4096):
    """prep6 + fused6."""
    pre = prep6(y, b=b, n=n, c=c, p=p, h=h, d=d, m=m, gate_code=gate_code, state_programs=state_programs,
                radix_chunk=radix_chunk)
    return fused6(y, pre, b=b, n=n, c=c, p=p, h=h, d=d, ks=ks, m=m, gate_code=gate_code, center=center,
                  key_scale=key_scale, gain=gain, readout=readout, out=out, tile=tile, rows=rows, warps=warps,
                  stages=stages)
