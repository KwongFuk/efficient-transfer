"""Optional LoRA recovery of a converted model (DiT-XL/2, SD3.5-Medium).

A frozen Linear W gets rank-r updates, y = W x + b + B A x (alpha / r = 1). A has orthonormal rows (QR of a Gaussian
matrix), B starts at zero, so training starts exactly at the converted model. A fused projection (the qkv Linear of
DiT) gets one (A, B) pair per output chunk (q, k, v).

Trainable during recovery: the LoRA factors and the new tensors of every ET layer (gate, gain, readout). All inherited
tensors, including biases and normalization weights, stay frozen; the key scale s_h is a fixed buffer.

Tensor names: <linear>.updates.<chunk>.a / .b. The trainable state (lora_state) is small (7.5M values for DiT-XL/2,
14.2M for SD3.5-Medium) and is restored with load_lora_state after the same add_lora_* call. For inference the
factors can be folded into the frozen weights (merge_lora), which is required before et.fast.to_fast.
"""
import torch
from torch import nn
from torch.nn import functional as F

from .attention import ETAttention

ET_TRAINABLE = ('gate.weight', 'gate.bias', 'gain', 'readout')


class LoRAPair(nn.Module):
    def __init__(self, out_features, in_features, rank, dtype):
        super().__init__()
        if not 0 < rank <= min(out_features, in_features):
            raise ValueError('invalid LoRA rank')
        basis = torch.randn(in_features, rank, dtype=dtype)                    # default (CPU) generator
        self.a = nn.Parameter(torch.linalg.qr(basis, mode='reduced').Q.T.contiguous())
        self.b = nn.Parameter(torch.zeros(out_features, rank, dtype=dtype))

    def forward(self, x):
        return F.linear(F.linear(x, self.a), self.b)


class LoRALinear(nn.Module):
    """Frozen `base` Linear plus one LoRA pair per output chunk. The factors are kept in float32 (float64 for a
    float64 base) even when the base weight is half precision."""

    def __init__(self, base, rank, chunks=1):
        super().__init__()
        if not isinstance(base, nn.Linear) or base.out_features % chunks:
            raise ValueError('expected a Linear whose outputs split evenly into chunks')
        dtype = torch.float64 if base.weight.dtype == torch.float64 else torch.float32
        self.base = base.requires_grad_(False)
        self.in_features, self.out_features = base.in_features, base.out_features
        self.updates = nn.ModuleList([LoRAPair(base.out_features // chunks, base.in_features, rank, dtype)
                                      for _ in range(chunks)]).to(base.weight.device)

    @property
    def weight(self):                    # frozen weight (dtype / device lookups of the ET modules)
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):
        return self.base(x) + torch.cat([u(x) for u in self.updates], -1)

    @torch.no_grad()
    def merged(self):
        """Plain Linear with W + B A folded in (in the dtype of the base weight)."""
        w = self.base.weight
        lin = nn.Linear(self.in_features, self.out_features, bias=self.base.bias is not None, device=w.device,
                        dtype=w.dtype)
        lin.weight.copy_(torch.cat([wc + (u.b @ u.a).to(wc.dtype)
                                    for wc, u in zip(w.chunk(len(self.updates), 0), self.updates)], 0))
        if self.base.bias is not None:
            lin.bias.copy_(self.base.bias)
        return lin.requires_grad_(False)


def add_lora(model, targets, rank=8, seed=0, proxy=False):
    """Wrap each (parent module, attribute, chunks) of `targets` with LoRALinear, in order.

    The factors are drawn from the CPU generator seeded with `seed`, in target order, so they do not depend on the
    device of the model. proxy=True first constructs a throw-away Linear of the target shape for every target (the
    random stream of the SD3.5 recipe). Freezes the whole model, then marks the LoRA factors and the new ET tensors
    trainable. Returns the names of the trainable tensors."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for parent, attr, chunks in targets:
            base = getattr(parent, attr)
            if proxy:
                dtype = torch.float64 if base.weight.dtype == torch.float64 else torch.float32
                nn.Linear(base.in_features, base.out_features, bias=False, dtype=dtype)
            setattr(parent, attr, LoRALinear(base, rank, chunks))
    return set_trainable(model)


def set_trainable(model):
    """LoRA factors and the new ET tensors trainable, everything else frozen. Returns the trainable names."""
    model.requires_grad_(False)
    for mod in model.modules():
        if isinstance(mod, LoRALinear):
            mod.updates.requires_grad_(True)
        elif isinstance(mod, ETAttention):
            for name, p in mod.named_parameters(recurse=False):
                p.requires_grad_(True)
            mod.gate.requires_grad_(True)
    return [n for n, p in model.named_parameters() if p.requires_grad]


def lora_optimizer(model, lr, weight_decay=0., betas=(.9, .999), eps=1e-8, split_groups=False):
    """AdamW over the trainable tensors. split_groups=True uses two groups with the same hyper-parameters (new ET
    tensors first, then LoRA factors), the order of the SD3.5 recipe."""
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if split_groups:
        groups = [dict(params=[p for n, p in named if '.updates.' not in n]),
                  dict(params=[p for n, p in named if '.updates.' in n])]
    else:
        groups = [dict(params=[p for _, p in named])]
    return torch.optim.AdamW(groups, lr=lr, weight_decay=weight_decay, betas=tuple(betas), eps=eps, foreach=False)


def lora_state(model):
    """Trainable tensors (LoRA factors and new ET tensors) as float32 CPU tensors."""
    return {n: p.detach().float().cpu().contiguous() for n, p in model.named_parameters() if p.requires_grad}


@torch.no_grad()
def load_lora_state(model, state):
    """Inverse of lora_state for a model prepared with the same add_lora_* call."""
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    if set(params) != set(state):
        missing, extra = sorted(set(params) - set(state)), sorted(set(state) - set(params))
        raise KeyError(f'LoRA state does not match the model: missing {missing[:3]}, unexpected {extra[:3]}')
    for n, p in params.items():
        p.copy_(state[n])
    return model


@torch.no_grad()
def merge_lora(model, path=None):
    """Fold LoRA updates into the frozen weights (in place); returns the number of merged Linear layers.

    merge_lora(model): replace every LoRALinear of a model prepared with add_lora_* by a plain Linear.
    merge_lora(model, 'lora.safetensors'): W += B @ A for every '<linear>.lora_A.weight' / '.lora_B.weight' pair of
    the file (rank 8, scale 1; the DiT qkv update is one block-diagonal rank-24 pair). The sum is formed in float32
    and rounded once to the weight dtype. Apply it to the teacher before load_et_dit / load_et_sd35 (the attention
    output projection of a converted DiT block, attn.out_proj, is also found under its teacher name attn.proj)."""
    if path is not None:
        return _merge_lora_file(model, path)
    count = 0
    for mod in list(model.modules()):
        for child_name, child in list(mod.named_children()):
            if isinstance(child, LoRALinear):
                setattr(mod, child_name, child.merged())
                count += 1
    return count


def _resolve(model, name):
    try:
        return model.get_submodule(name)
    except AttributeError:
        if name.endswith('.attn.proj'):                       # converted DiT / ViT block: proj -> out_proj
            return model.get_submodule(name[:-len('proj')] + 'out_proj')
        raise


def _merge_lora_file(model, path):
    from safetensors.torch import load_file
    sd = load_file(str(path))
    names = sorted({k.rsplit('.lora_', 1)[0] for k in sd})
    if len(sd) != 2 * len(names):
        raise KeyError(f'{path}: expected <linear>.lora_A.weight / .lora_B.weight pairs')
    for n in names:
        lin = _resolve(model, n)
        if isinstance(lin, LoRALinear):
            raise ValueError('merge a LoRA file into plain Linear layers, not into a model prepared with add_lora_*')
        a, b = sd[n + '.lora_A.weight'], sd[n + '.lora_B.weight']
        if lin.weight.shape != (b.shape[0], a.shape[1]) or a.shape[0] != b.shape[1]:
            raise ValueError(f'{n}: LoRA shapes {tuple(b.shape)} @ {tuple(a.shape)} do not match {tuple(lin.weight.shape)}')
        w = lin.weight
        update = b.to(w.device, torch.float32) @ a.to(w.device, torch.float32)
        w.copy_((w.float() + update).to(w.dtype) if w.dtype != torch.float64 else w + update.double())
    return len(names)


def lora_factors(model):
    """LoRA factors of a model prepared with add_lora_* in the release file format: '<linear>.lora_A.weight' [r', in]
    and '<linear>.lora_B.weight' [out, r'] with B @ A equal to the summed update (a chunked Linear gets one
    block-diagonal pair of rank chunks x r). Names use the teacher module names (attn.proj for DiT)."""
    out = {}
    for name, mod in model.named_modules():
        if isinstance(mod, LoRALinear):
            a = torch.cat([u.a.detach().float().cpu() for u in mod.updates], 0)
            b = torch.block_diag(*[u.b.detach().float().cpu() for u in mod.updates])
            if name.endswith('.attn.out_proj'):
                name = name[:-len('out_proj')] + 'proj'
            out[name + '.lora_A.weight'], out[name + '.lora_B.weight'] = a.contiguous(), b.contiguous()
    return out


def save_lora_safetensors(model, path):
    """Write lora_factors(model) to a safetensors file (read back with merge_lora(model, path))."""
    from safetensors.torch import save_file
    save_file(lora_factors(model), str(path), metadata={'format': 'et-v1-lora', 'merge': 'W += B @ A'})


def save_recovered(model, folder):
    """Release layout of a LoRA-recovered model: <folder>/lora.safetensors (factors) and, for a converted model,
    <folder>/et_state.safetensors (trained ET tensors). Load: merge_lora(teacher, lora) then load_et_* (et_state)."""
    from pathlib import Path
    from .convert import et_state, save_et_safetensors
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    save_lora_safetensors(model, folder / 'lora.safetensors')
    if et_state(model):
        save_et_safetensors(model, folder / 'et_state.safetensors')
    return folder

