"""ET attention: mean-anchored hybrid attention (paper Sec. 3.1, Eqs. 1-6).

For one head and a patch query i, keys are split into a disjoint exact set E(i) and remote set R(i):
  E(i) = prefix tokens (e.g. CLS / text)  +  k x k NAT window around i  +  s shared keys
         (top-s patch keys by k_j . mean_i(q_i), chosen per image and head);
  R(i) = all other patch tokens.
The output is (Eq. 5)
  y_i = g_i * y^E_i + (1 - g_i) * ( vbar_R(i) + gamma_h * (c_i @ P_h) )
with y^E_i the exact softmax over E(i), vbar_R(i) the exact remote value mean, c_i the centered read of one
scan-free global state (Eqs. 3-4) and g_i the mass gate (Eq. 6). Prefix queries keep full softmax (g = 1).
Everything is followed by the frozen output projection W_o.

Conventions: tensors are [B, H, N, d] with N = p prefix tokens + L patch tokens (row-major side x side grid).
Row vectors: the readout acts as c_i @ P_h (P_h^T in the column notation of the paper).
New parameters per layer: gate (w_h, b_h), gain (gamma_h), readout (P_h), key_scale (s_h), and the choice of
the remote-mass proxy phi (one of PHI). All teacher weights (QKV, W_o, norms) are reused unchanged.

Two evaluations of the exact branch give the same numbers:
  impl='dense'  : boolean [B, H, N, N] visibility mask (O(N^2) memory; simplest to read; used for calibration),
  impl='sparse' : gathers only the O(p + k^2 + s) visible keys per query and forms all remote sums as
                  (total - window - shared keys outside the window), O(N (k^2 + s) d) time.
rule='delta' (ablation, ET-D) replaces the global state of Eq. 3 by a bidirectional Gated DeltaNet scan.
"""
import math
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch import nn

PHI = ('count', 'meank', 'elu')   # remote partition proxies: |R|, |R| exp(q . kbar_R / sqrt d), ELU+1 kernel


def nat_window(side, kernel, device=None):
    """[side^2, kernel^2] raster positions of the k x k NAT window of every patch (clamped at the borders)."""
    if kernel < 1 or kernel % 2 != 1 or kernel > side:
        raise ValueError(f'NAT kernel {kernel} on a {side}x{side} grid')
    start = (torch.arange(side, device=device) - kernel // 2).clamp(0, side - kernel)
    rows = start[:, None] + torch.arange(kernel, device=device)                          # [side, k]
    return (rows[:, None, :, None] * side + rows[None, :, None, :]).reshape(side * side, kernel * kernel)


class ETAttention(nn.Module):
    """ET operator with its new parameters. Subclasses supply heads(x) -> q, k, v and the output projection."""

    # Mixed-precision layout of the SD3.5 layers: the exact softmax of the dense path and the text rows of the sparse
    # path use scaled_dot_product_attention, log Z_E of the gate (and the sparse patch rows) are computed from float32
    # copies of q and k, and the remote sums and the global-state read run in float32 even inside an autocast region.
    # In float32 / float64 without autocast the result is unchanged up to rounding.
    fp32_remote = False

    def __init__(self, dim, num_heads, kernel=7, shared=32, prefix=1, rule='global', impl='dense', device=None,
                 dtype=torch.float32):
        super().__init__()
        if rule not in ('global', 'delta') or impl not in ('dense', 'sparse'):
            raise ValueError('rule must be global|delta, impl dense|sparse')
        self.dim, self.num_heads, self.head_dim = dim, num_heads, dim // num_heads
        self.kernel, self.shared, self.prefix, self.rule, self.impl = kernel, shared, prefix, rule, impl
        h, d, f = num_heads, self.head_dim, dict(device=device, dtype=dtype)
        self.gate = nn.Linear(dim, h, **f)                  # w_h, b_h of Eq. 6 (fits log Z_R - log phi)
        nn.init.zeros_(self.gate.weight); nn.init.constant_(self.gate.bias, 1.4)
        self.gain = nn.Parameter(torch.ones(h, **f))        # gamma_h of Eq. 5
        self.readout = nn.Parameter(torch.eye(d, **f).repeat(h, 1, 1))   # P_h of Eq. 5, identity prior
        self.register_buffer('key_scale', torch.full((h,), math.sqrt(d), **f))   # s_h of Eq. 3
        # Delta ablation only: constant per-head decay rate (a = exp(-rate)) and write strength b.
        self.register_buffer('rate', torch.full((h,), 1e-7, **f))
        self.register_buffer('write', torch.full((h,), 1 / 64, **f))
        self.mass_phi = 'count'                             # chosen per layer at calibration (PHI)

    # ------------------------------------------------------------------ to be provided by adapters
    def heads(self, x):
        raise NotImplementedError                           # adapters also set self.out_proj (frozen W_o, nn.Linear)

    # ------------------------------------------------------------------ exact set
    def shared_keys(self, q, k):
        """[B, H, s] patch positions of the s shared exact keys: top-s of k_j . mean_i(q_i) over patches."""
        p = self.prefix
        score = (k[:, :, p:] @ q[:, :, p:].mean(-2, keepdim=True).transpose(-1, -2))[..., 0]
        return score.topk(self.shared, -1).indices

    def visible_mask(self, q, k, sidx=None):
        """Dense [B, H, N, N] exact-set mask: prefix rows see all keys; patch row i sees prefix + window + shared."""
        b, h, n, _ = q.shape
        p, length = self.prefix, n - self.prefix
        body = torch.zeros(length, length, dtype=torch.bool, device=q.device)
        body.scatter_(1, nat_window(math.isqrt(length), self.kernel, q.device), True)
        mask = torch.ones(n, n, dtype=torch.bool, device=q.device)
        mask[p:, p:] = body
        mask = mask[None, None].expand(b, h, n, n).clone()
        if self.shared:
            cols = torch.zeros(b, h, n, dtype=torch.bool, device=q.device)
            cols.scatter_(-1, p + (self.shared_keys(q, k) if sidx is None else sidx), True)
            mask[:, :, p:] |= cols[:, :, None, :]
        return mask

    def phi_features(self, k):
        """Per-key feature whose remote sum enters log phi ('count' needs none)."""
        d = self.head_dim
        return {'count': None, 'meank': k, 'elu': F.elu(k * d ** -.25) + 1}[self.mass_phi]

    def exact_branch(self, q, k, v, work):
        """Exact softmax over E(i) and the remote sums over R(i).

        Returns local [B,H,N,d] (y^E; prefix rows = full softmax), lse [B,H,L] (log Z_E of patch rows),
        count [B,H,L] (|R(i)|) and remote sums of v and of the phi feature over R(i) [B,H,L,*] (dtype `work`)."""
        p, d = self.prefix, self.head_dim
        sidx = self.shared_keys(q, k) if self.shared else None
        kr, vr = k[:, :, p:].to(work), v[:, :, p:].to(work)
        feat = self.phi_features(kr)
        rhs = vr if feat is None else torch.cat([vr, feat], -1)
        if self.impl == 'dense':
            mask = self.visible_mask(q, k, sidx)
            if self.fp32_remote:
                local = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
                logits = (q[:, :, p:].float() @ k.float().transpose(-2, -1) / math.sqrt(d)).masked_fill(
                    ~mask[:, :, p:], float('-inf'))
                lse = logits.to(work).logsumexp(-1)
            else:
                logits = ((q @ k.transpose(-2, -1)) * d ** -.5).masked_fill(~mask, float('-inf'))
                local = logits.softmax(-1).nan_to_num(0.) @ v
                lse = logits[:, :, p:].to(work).logsumexp(-1)
            remote = (~mask[:, :, p:, p:]).to(work)
            with self._remote_precision(q):
                count, rsum = remote.sum(-1), remote @ rhs
        else:
            local, lse, count, rsum = self._exact_sparse(q, k, v, sidx, rhs, work)
        return local, lse, count, rsum[..., :d], (None if feat is None else rsum[..., d:])

    def _exact_sparse(self, q, k, v, sidx, rhs, work, rows=1024):
        """Same quantities as the dense branch from O(p + k^2 + s) gathered keys per patch query."""
        p, d = self.prefix, self.head_dim
        b, h, n, _ = q.shape
        length = n - p
        widx = nat_window(math.isqrt(length), self.kernel, q.device)                     # [L, k^2]
        if sidx is None:
            sidx = widx.new_zeros(b, h, 0)
        if self.fp32_remote:                         # SD3.5 layout: text rows by SDPA, patch rows from float32 copies
            head = [F.scaled_dot_product_attention(q[:, :, :p], k, v)] if p else []
            out_dtype, (q, k, v) = q.dtype, (t.to(work) for t in (q, k, v))
        else:
            head = [((q[:, :, :p] @ k.transpose(-2, -1)) * d ** -.5).softmax(-1) @ v] if p else []
            out_dtype = q.dtype
        kp, vp = k[:, :, p:], v[:, :, p:]
        g = lambda t, i: t.gather(2, i[..., None].expand(-1, -1, -1, t.shape[-1]))
        ks, vs, rs = g(kp, sidx), g(vp, sidx), g(rhs, sidx)                              # shared keys [B,H,s,*]
        total = rhs.sum(-2, keepdim=True)
        local, lse, count, rsum = [], [], [], []
        for r0 in range(0, length, rows):
            wi = widx[r0:r0 + rows]                                                      # [R, k^2]
            qr = q[:, :, p + r0:p + r0 + len(wi)]
            dup = (sidx[:, :, None, :, None] == wi[None, None, :, None, :]).any(-1)       # shared key in window
            lg = torch.cat([qr @ k[:, :, :p].transpose(-1, -2),                          # prefix keys
                            (qr[:, :, :, None] * kp[:, :, wi]).sum(-1),                  # window keys
                            (qr @ ks.transpose(-1, -2)).masked_fill(dup, float('-inf'))], -1) * d ** -.5
            pr = lg.softmax(-1)
            pt, pw, ps = pr.split([p, wi.shape[1], sidx.shape[-1]], -1)
            local.append((pt @ v[:, :, :p] + (pw[..., None] * vp[:, :, wi]).sum(-2) + ps @ vs).to(out_dtype))
            lse.append(lg.to(work).logsumexp(-1))
            keep = (~dup).to(work)
            count.append(length - wi.shape[1] - keep.sum(-1))
            with self._remote_precision(q):
                rsum.append(total - rhs[:, :, wi].sum(-2) - keep @ rs)
        cat = lambda t: torch.cat(t, 2)
        return torch.cat(head + local, 2), cat(lse), cat(count), cat(rsum)

    # ------------------------------------------------------------------ remote branch
    def _remote_precision(self, t):
        return torch.autocast(t.device.type, enabled=False) if self.fp32_remote else nullcontext()

    def remote_read(self, q, k, v, x, work):
        """[o_i ; o_i^(1)] of Eq. 3 for patch rows, [B, H, L, d + 1]."""
        with self._remote_precision(q):
            return self._remote_read(q, k, v, x, work)

    def _remote_read(self, q, k, v, x, work):
        p, d = self.prefix, self.head_dim
        qb, kb, vb = (t[:, :, p:].to(work) for t in (q, k, v))
        kt = F.normalize(kb - kb.mean(-2, keepdim=True), dim=-1)                          # centered, l2-normalized
        qs = qb * self.key_scale.to(work)[None, :, None, None] / math.sqrt(d)            # s_h q / sqrt(d)
        aug = torch.cat([vb, torch.ones_like(vb[..., :1])], -1)                          # [v_j ; 1]
        if self.rule == 'global':
            return qs @ (kt.transpose(-1, -2) @ aug) / kb.shape[2]                        # S_h = sum_j kt_j [v_j;1]^T
        read, mass = delta_scan(qs, kt, aug, -self.rate.to(work), self.write.to(work))
        return read / mass.clamp_min(1e-12)[..., None]

    def log_phi(self, q, count, ksum, work):
        """log phi_i of Eq. 6 for patch rows [B, H, L]."""
        p, d = self.prefix, self.head_dim
        qb, c = q[:, :, p:].to(work), count.clamp_min(1)
        if self.mass_phi == 'count':
            return c.log()
        if self.mass_phi == 'meank':
            return c.log() + (qb * ksum).sum(-1) / c / math.sqrt(d)
        return ((F.elu(qb * d ** -.25) + 1) * ksum).sum(-1).clamp_min(1e-30).log()

    def components(self, x):
        """All pieces of Eq. 5: y^E [B,H,N,d], vbar_R and c [B,H,L,d], gate g [B,H,L] (patch rows)."""
        work = torch.float64 if x.dtype == torch.float64 else torch.float32
        q, k, v = self.heads(x)
        local, lse, count, vsum, ksum = self.exact_branch(q, k, v, work)
        mean = vsum / count.clamp_min(1)[..., None]                                       # vbar_R(i)
        o = self.remote_read(q, k, v, x, work)
        corr = o[..., :-1] - o[..., -1:] * mean                                           # c_i, Eq. 4
        score = self.gate(x[:, self.prefix:].to(self.gate.weight.dtype)).transpose(1, 2).to(work)
        gate = torch.sigmoid(lse - self.log_phi(q, count, ksum, work) - score)            # Eq. 6
        return dict(local=local.to(work), mean=mean, corr=corr, gate=gate)

    def mix(self, c, gate=None, readout=None):
        """Pre-W_o context [B, N, H*d] of Eq. 5 (prefix rows: exact softmax)."""
        p = self.prefix
        g = (c['gate'] if gate is None else gate)[..., None]
        P = (self.readout if readout is None else readout).to(c['mean'].dtype)
        remote = c['mean'] + (self.gain.to(P.dtype)[None, :, None, None] * c['corr']) @ P[None]
        ctx = torch.cat([c['local'][:, :, :p], g * c['local'][:, :, p:] + (1 - g) * remote], 2)
        b, h, n, d = ctx.shape
        return ctx.transpose(1, 2).reshape(b, n, h * d)

    def patch_output(self, ctx):
        """W_o applied to the patch rows of a context [B, N, H*d] -> [B, L, C]."""
        return self.out_proj(ctx[:, self.prefix:].to(self.out_proj.weight.dtype))

    # ------------------------------------------------------------------ (de)serialization of non-tensor state
    def get_extra_state(self):
        return dict(mass_phi=self.mass_phi, rule=self.rule, kernel=self.kernel, shared=self.shared, prefix=self.prefix)

    def set_extra_state(self, state):
        if (state['kernel'], state['shared'], state['prefix']) != (self.kernel, self.shared, self.prefix):
            raise ValueError('ET state was calibrated for a different exact set')
        self.mass_phi, self.rule = state['mass_phi'], state['rule']


def delta_scan(q, k, aug, log_a, b):
    """Bidirectional Gated DeltaNet read (ET-D ablation), reference token loop over the raster order.

    S_t = a (I - b k_t k_t^T) S_{t-1} + b k_t aug_t^T,  m_t = a m_{t-1} + b  (constant per-head a = exp(log_a), b).
    Forward scan reads q_t S_t after writing t (inclusive), backward scan reads before writing t (exclusive);
    reads and masses of both directions are summed. Returns read [B,H,L,d+1] and mass [B,H,L]."""
    bsz, h, length, d = k.shape
    a, b = log_a.exp()[None, :, None, None], b[None, :, None, None]
    read, mass = torch.zeros_like(aug), aug.new_zeros(bsz, h, length)
    for order, inclusive in ((range(length), True), (range(length - 1, -1, -1), False)):
        S, m = aug.new_zeros(bsz, h, d, d + 1), aug.new_zeros(bsz, h)
        for t in order:
            if not inclusive:
                read[:, :, t] += (q[:, :, t, None] @ S)[:, :, 0]; mass[:, :, t] += m
            kt = k[:, :, t]
            S = a * S + b * kt[..., None] * (aug[:, :, t] - a[..., 0] * (kt[..., None] * S).sum(-2))[..., None, :]
            m = a[..., 0, 0] * m + b[..., 0, 0]
            if inclusive:
                read[:, :, t] += (q[:, :, t, None] @ S)[:, :, 0]; mass[:, :, t] += m
    return read, mass


class ETViTAttention(ETAttention):
    """Drop-in replacement of a timm / DiT `Attention` (fused qkv Linear, proj Linear, num_heads)."""

    def __init__(self, base, kernel=7, shared=32, prefix=1, rule='global', impl='dense'):
        w = base.qkv.weight                                 # new parameters: teacher device, float32 (or float64)
        super().__init__(base.qkv.in_features, base.num_heads, kernel, shared, prefix, rule, impl, w.device,
                         torch.float64 if w.dtype == torch.float64 else torch.float32)
        self.qkv, self.out_proj = base.qkv, base.proj                     # frozen teacher weights (shared)
        self.q_norm = getattr(base, 'q_norm', nn.Identity())
        self.k_norm = getattr(base, 'k_norm', nn.Identity())

    def heads(self, x):
        b, n, _ = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        return self.q_norm(q), self.k_norm(k), v

    def forward(self, x, attn_mask=None, **unused):     # newer timm blocks pass attn_mask / is_causal
        if attn_mask is not None:
            raise ValueError('ET attention does not take an attention mask')
        c = self.components(x)
        ctx = self.mix(c).to(self.out_proj.weight.dtype)
        return self.out_proj(ctx).to(x.dtype)                               # prefix rows: exact softmax output
