"""Gradient-free calibration of one ET layer by alternating least squares (paper Sec. 3.2, Alg. 1 lines 3-10).

Input: layer inputs X [n, N, C] and the teacher's projected attention outputs Y [n, N, C] of the same layer.
Objective (Eq. 7): relative MSE of the patch rows,  sum ||Y - ET(X)||^2 / sum ||Y||^2.
Steps (all closed form, float64 solves, no gradients):
  1. key scale       s_h = sqrt(mean_j ||k_j - kbar||^2)                         (teacher key statistics)
  2. gate            ridge of t = log Z_R - log phi on x, for each phi in PHI; keep phi with lowest
                     MSE between sigma(log Z_E - log phi - w^T x - b) and the true exact-set mass m_i
  3. gain            weighted LS of gamma_h * c_i to y^R_i - vbar_R(i), weights (1 - m_i)^2
  4. readout         ridge with identity prior: min ||sum_h Z_h P_h W_h^T - R||^2 + lam_h ||P_h - I||^2,
                     solved by block-coordinate two-sided eigen solves (8 sweeps)
  5. refinement x R  per-token H x H ridge for output-optimal gates -> refit gate -> refit readout;
                     each step is kept only if the layer relative MSE (Eq. 7) on the fitting set drops.
Delta ablation: before step 3, the constant per-head (write, decay) pair is chosen from DELTA_CANDIDATES by
the layer relative MSE (each candidate with its own fitted gain).
Statistics that need per-query targets use the probe rows: every second patch query (0, 2, 4, ...).
"""
import math

import torch

from .attention import PHI

# ---- constants (identical to the implementation behind the paper) ---------------------------------------------
GATE_RIDGE = 0.1            # eta = GATE_RIDGE * mean diag of the centered input Gram (gate fit and gate refit)
GATE_CLIP = (0.005, 0.995)  # clipping of target gates before the logit
GAIN_CLIP = 4.0             # |gamma_h| <= 4
READOUT_RIDGE = 0.003       # lam_h = READOUT_RIDGE * tr(A_h) tr(B_h) / d^2
READOUT_SWEEPS = 8          # block-coordinate sweeps over heads
REFINE_RIDGE = 0.01         # lam_t = REFINE_RIDGE * tr(D_t D_t^T) / H in the per-token gate problem
REFINE_ROUNDS = 2           # default R
DELTA_CANDIDATES = [(0.1, 0.0), (1., 0.0), (1., .25), (4., .25), (4., 1.)]   # (write_mult, decay_mult)


def _batches(n, size):
    return [slice(i, min(i + size, n)) for i in range(0, n, size)]


@torch.no_grad()
def rel_mse(m, X, Y, mb=64):
    """Eq. 7 on the patch rows."""
    err = energy = 0.
    for s in _batches(len(X), mb):
        y, t = m(X[s])[:, m.prefix:].double(), Y[s][:, m.prefix:].double()
        err += float((y - t).square().sum()); energy += float(t.square().sum())
    return err / energy


@torch.no_grad()
def teacher_statistics(m, X, mb):
    """Softmax statistics of the teacher attention on X, computed with the layer's own exact set."""
    p, h, d = m.prefix, m.num_heads, m.head_dim
    length = X.shape[1] - p
    qi = torch.arange(0, length, 2, device=X.device)                       # probe patch queries
    acc = dict(ksq=0., kcount=0, rows=[], mass=[], yR=[], lze=[], lzr=[], span_n=0., span_d=0., eff_n=0., eff_c=0)
    for s in _batches(len(X), mb):
        q, k, v = m.heads(X[s])
        kp = k[:, :, p:]
        acc['ksq'] += (kp - kp.mean(-2, keepdim=True)).double().square().sum((0, 2, 3))
        acc['kcount'] += kp.shape[0] * kp.shape[2]
        lg = (q[:, :, p + qi] @ k.transpose(-1, -2)) * d ** -.5            # [B, H, Q, N]
        vis = m.visible_mask(q, k)[:, :, p + qi]
        probs = lg.softmax(-1) * ~vis                                       # remote part of the softmax
        mass = probs.sum(-1)                                                # 1 - m_i
        acc['mass'].append(mass.double())
        acc['yR'].append(((probs @ v) / mass.clamp_min(1e-9)[..., None]).double())     # y^R_i
        acc['lze'].append(lg.masked_fill(~vis, float('-inf')).logsumexp(-1).double())  # log Z_E
        acc['lzr'].append(lg.masked_fill(vis, float('-inf')).logsumexp(-1).double())   # log Z_R
        acc['rows'].append(X[s][:, p + qi].double())
        if m.rule == 'delta':                                               # scan length scales (1-D raster distance)
            dist = (qi[:, None] - (torch.arange(X.shape[1], device=X.device)[None] - p)).abs()
            acc['span_n'] += (probs * dist).double().sum((0, 2, 3)); acc['span_d'] += probs.double().sum((0, 2, 3))
            acc['eff_n'] += (mass.square() / probs.square().sum(-1).clamp_min(1e-9)).double().sum((0, 2))
            acc['eff_c'] += mass.shape[0] * mass.shape[2]
    st = dict(qi=qi, key_scale=(acc['ksq'] / acc['kcount']).sqrt(),
              mass=torch.cat(acc['mass']), yR=torch.cat(acc['yR']),
              lze=torch.cat(acc['lze']), lzr=torch.cat(acc['lzr']), rows=torch.cat(acc['rows']).reshape(-1, m.dim))
    if m.rule == 'delta':
        st['span'] = (acc['span_n'] / acc['span_d'].clamp_min(1e-9)).clamp_min(1)
        st['effective'] = (acc['eff_n'] / acc['eff_c']).clamp_min(1)
    return st


def _ridge(xr, t):
    """Shared-Gram ridge: w = (X_c^T X_c / M + eta I)^-1 X_c^T t_c / M, b = tbar - xbar w (one column per head)."""
    xm, tm = xr.mean(0), t.mean(0)
    xc = xr - xm
    gram = xc.T @ xc / len(xc)
    eta = GATE_RIDGE * gram.diag().mean().clamp_min(1e-8)
    w = torch.linalg.solve(gram + eta * torch.eye(len(gram), dtype=gram.dtype, device=gram.device),
                           xc.T @ (t - tm) / len(xc))
    return w, tm - xm @ w


def _set_gate(m, w, b):
    m.gate.weight.copy_(w.T.to(m.gate.weight.dtype)); m.gate.bias.copy_(b.to(m.gate.bias.dtype))


@torch.no_grad()
def fit_gate(m, X, st, mb):
    """Step 2: gate ridge on log Z_R - log phi, phi chosen by the exact-mass MSE."""
    p, h = m.prefix, m.num_heads
    flat = lambda t: t.transpose(1, 2).reshape(-1, h)                     # [B, H, Q] -> [B*Q, H]
    lze, lzr = flat(st['lze']), flat(st['lzr'])
    target = torch.sigmoid(lze - lzr)                                       # true exact-set mass m_i
    work = torch.float64 if X.dtype == torch.float64 else torch.float32
    best = None
    for phi in PHI:
        m.mass_phi = phi
        lphi = []
        for s in _batches(len(X), mb):
            q, k, v = m.heads(X[s])
            _, _, count, _, ksum = m.exact_branch(q, k, v, work)
            lphi.append(m.log_phi(q, count, ksum, work)[:, :, st['qi']].double())
        lphi = flat(torch.cat(lphi))
        w, b = _ridge(st['rows'], lzr - lphi)
        err = float((torch.sigmoid(lze - lphi - st['rows'] @ w - b) - target).square().mean())
        if best is None or err < best[0]:
            best = (err, phi, w, b)
    _, m.mass_phi, w, b = best
    _set_gate(m, w, b)
    return dict(mass_phi=m.mass_phi, gate_mass_mse=best[0])


@torch.no_grad()
def fit_gain(m, X, st, mb):
    """Step 3: gamma_h = sum w c (y^R - vbar) / sum w c^2 over probe rows, w = (1 - m_i)^2."""
    num = den = 0.
    for s in _batches(len(X), mb):
        c = m.components(X[s])
        rows = slice(s.start, s.stop)
        corr, mean = c['corr'][:, :, st['qi']].double(), c['mean'][:, :, st['qi']].double()
        wt = st['mass'][rows].square()[..., None]
        num = num + (wt * corr * (st['yR'][rows] - mean)).sum((0, 2, 3))
        den = den + (wt * corr.square()).sum((0, 2, 3))
    gain = (num / den.clamp_min(1e-9)).clamp(-GAIN_CLIP, GAIN_CLIP)
    m.gain.copy_(gain.to(m.gain.dtype))
    return gain


@torch.no_grad()
def fit_readout(m, X, Y, qi, mb):
    """Step 4: P_h by ridge toward I through the frozen W_o, on the probe rows (centered readout)."""
    h, d, p, C = m.num_heads, m.head_dim, m.prefix, m.dim
    zz = torch.zeros(C, C, dtype=torch.float64, device=X.device); zr = torch.zeros_like(zz)
    for s in _batches(len(X), mb):
        c = m.components(X[s])
        g = c['gate'][..., None]
        b = X[s].shape[0]
        flat = lambda t: t.transpose(1, 2).reshape(b, t.shape[2], C)
        fixed = g * c['local'][:, :, p:] + (1 - g) * c['mean']             # everything except the P_h term
        z = flat((1 - g) * m.gain.to(g.dtype)[None, :, None, None] * c['corr'])[:, qi].reshape(-1, C).double()
        y_fixed = m.out_proj(flat(fixed)[:, qi].to(m.out_proj.weight.dtype))
        r = (Y[s][:, p + qi] - y_fixed).reshape(-1, C).double()
        zz += z.T @ z; zr += z.T @ r
    wo = m.out_proj.weight.double()                                        # [C_out, C]
    blk = [slice(i * d, (i + 1) * d) for i in range(h)]
    eye = torch.eye(d, dtype=torch.float64, device=X.device)
    P = [eye.clone() for _ in range(h)]
    lam, eig = [], []
    for bi in blk:
        A, B = zz[bi, bi], wo[:, bi].T @ wo[:, bi]
        lam.append(READOUT_RIDGE * A.trace() * B.trace() / d ** 2)
        eig.append((torch.linalg.eigh(A), torch.linalg.eigh(B)))
    for _ in range(READOUT_SWEEPS):                                        # A_i P_i B_i + lam_i P_i = rhs_i
        for i, bi in enumerate(blk):
            rhs = zr[bi] @ wo[:, bi] + lam[i] * eye
            for j, bj in enumerate(blk):
                if j != i:
                    rhs -= zz[bi, bj] @ P[j] @ (wo[:, bj].T @ wo[:, bi])
            (ea, ua), (eb, ub) = eig[i]
            P[i] = ua @ ((ua.T @ rhs @ ub) / (ea[:, None] * eb[None, :] + lam[i])) @ ub.T
    m.readout.copy_(torch.stack(P).to(m.readout.dtype))


@torch.no_grad()
def _gate_targets(m, x, y, qi):
    """Output-optimal gates g* of the probe tokens (H x H ridge) -> gate-score targets log Z_E - log phi - logit g*."""
    p, h, d, C = m.prefix, m.num_heads, m.head_dim, m.dim
    work = torch.float64 if x.dtype == torch.float64 else torch.float32
    q, k, v = m.heads(x)
    _, lse, count, _, ksum = m.exact_branch(q, k, v, work)
    free = (lse - m.log_phi(q, count, ksum, work))[:, :, qi].double()      # gate logit without w^T x + b
    c = m.components(x)
    remote = c['mean'] + (m.gain.to(work)[None, :, None, None] * c['corr']) @ m.readout.to(work)[None]
    u = (c['local'][:, :, p + qi] - remote[:, :, qi]).double()               # l_h - r_h  [B, H, Q, d]
    W = m.out_proj.weight.double().reshape(-1, h, d)                         # W_o blocks [C_out, H, d]
    D = torch.einsum('bhqe,che->bqhc', u, W)                                 # D_h = W_h (l_h - r_h)
    y_r = m.patch_output(m.mix(c, gate=torch.zeros_like(c['gate'])))[:, qi]  # output with all gates 0
    r = (y[:, p + qi] - y_r).double()
    G = D @ D.transpose(-1, -2)                                              # [B, Q, H, H]
    g0 = c['gate'][:, :, qi].double().transpose(1, 2)
    lam = REFINE_RIDGE * G.diagonal(dim1=-2, dim2=-1).sum(-1, keepdim=True) / h
    gs = torch.linalg.solve(G + lam[..., None] * torch.eye(h, dtype=G.dtype, device=G.device),
                            (D @ r[..., None])[..., 0] + lam * g0).clamp(*GATE_CLIP)
    return (free.transpose(1, 2) - torch.logit(gs)).reshape(-1, h), x[:, p + qi].reshape(-1, C).double()


@torch.no_grad()
def refine(m, X, Y, qi, mb, rounds=REFINE_ROUNDS):
    """Step 5: alternate gate refit and readout refit; keep a step only if Eq. 7 on the fitting set drops."""
    err = rel_mse(m, X, Y, mb)
    log = [('calibrated', err, True)]
    for r in range(rounds):
        for step in ('gate', 'readout'):
            keep = {k: t.clone() for k, t in m.state_dict().items() if k.startswith(('gate.', 'readout'))}
            if step == 'gate':
                t, xr = map(torch.cat, zip(*[_gate_targets(m, X[s], Y[s], qi) for s in _batches(len(X), mb)]))
                _set_gate(m, *_ridge(xr, t))
            else:
                fit_readout(m, X, Y, qi, mb)
            new = rel_mse(m, X, Y, mb)
            accepted = new < err
            if accepted:
                err = new
            else:
                m.load_state_dict(keep, strict=False)
            log.append((f'{step}{r}', new, accepted))
    return err, log


@torch.no_grad()
def calibrate_layer(m, X, Y, rounds=REFINE_ROUNDS, mb=64):
    """Calibrate all new parameters of ET layer m on (X, Y); returns a small report dict."""
    st = teacher_statistics(m, X, mb)
    m.key_scale.copy_(st['key_scale'].to(m.key_scale.dtype))
    info = fit_gate(m, X, st, mb)
    if m.rule == 'delta':                                                   # constant per-head write / decay
        best = None
        for wmul, dmul in DELTA_CANDIDATES:
            m.write.copy_((wmul / st['effective']).clamp(1e-4, .25).to(m.write.dtype))
            m.rate.copy_((dmul / st['span']).clamp_min(1e-7).to(m.rate.dtype))
            m.gain.fill_(1.)
            gain = fit_gain(m, X, st, mb)
            err = rel_mse(m, X, Y, mb)
            if best is None or err < best[0]:
                best = (err, m.write.clone(), m.rate.clone(), gain)
        _, w, r, gain = best
        m.write.copy_(w); m.rate.copy_(r); m.gain.copy_(gain.to(m.gain.dtype))
    else:
        m.gain.fill_(1.)
        fit_gain(m, X, st, mb)
    fit_readout(m, X, Y, st['qi'], mb)
    info['fit_rel_mse'], info['refine_log'] = refine(m, X, Y, st['qi'], mb, rounds)
    info['init_rel_mse'] = info['refine_log'][0][1]
    return info
