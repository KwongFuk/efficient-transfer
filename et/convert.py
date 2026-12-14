"""Model-agnostic conversion driver: capture layer inputs/targets with forward hooks, calibrate layer by layer.

  independent (classifiers): every layer is fitted on the teacher's own inputs X^m and outputs Y^m;
  sequential  (DiT)        : layer m is fitted on inputs X^m produced by the partially converted model
                             (layers < m already ET), with the teacher targets Y^m (teacher inputs -> teacher output).
For each layer the network prefix is re-run on the calibration batches and stopped at the layer (simple and generic;
an O(M) variant that streams cached block inputs gives the same numbers).
"""
import json

import torch

from .attention import ETAttention
from .calibrate import calibrate_layer


class _Stop(Exception):
    pass


@torch.no_grad()
def capture(run, batches, module, io, store='cpu'):
    """Run run(batch) for each batch and record io(args, kwargs, output) -> (x, y) of `module`; stop at the module."""
    rec = []

    def hook(mod, args, kwargs, out):
        x, y = io(args, kwargs, out)
        rec.append((x.to(store), y.to(store)))
        raise _Stop

    handle = module.register_forward_hook(hook, with_kwargs=True)
    try:
        for b in batches:
            try:
                run(b)
            except _Stop:
                continue
            raise RuntimeError('target module was not reached')
    finally:
        handle.remove()
    xs, ys = zip(*rec)
    return torch.cat(xs), torch.cat(ys)


def vit_io(args, kwargs, out):
    """(input, output) of a timm / DiT Attention call attn(x)."""
    return args[0], out


@torch.no_grad()
def convert(modules, make_et, install, run, batches, io=vit_io, sequential=False, rounds=2, mb=64, device=None,
            log=print):
    """Convert the attention `modules` (teacher modules, forward order) of one model in place.

    make_et(i, module) -> new ET module; install(i, et_or_None) puts the ET module (or the teacher module back) at
    position i; run(batch) runs the model forward on one calibration batch. Returns the ET modules and reports."""
    ets, reports = [], []
    for i, module in enumerate(modules):
        for j in range(len(modules)):                               # teacher pass: targets (and inputs if parallel)
            install(j, None)
        X, Y = capture(run, batches, module, io)
        if sequential:                                              # student pass: layers < i converted
            for j in range(i):
                install(j, ets[j])
            X, _ = capture(run, batches, module, io)
        et = make_et(i, module)
        dev = device or next(et.parameters()).device
        info = calibrate_layer(et, X.to(dev), Y.to(dev), rounds=rounds, mb=mb)
        info['layer'] = i
        log(f"layer {i}: phi={info['mass_phi']} rel_mse init {info['init_rel_mse']:.5f} -> {info['fit_rel_mse']:.5f}")
        ets.append(et); reports.append(info)
        del X, Y
    for j, et in enumerate(ets):
        install(j, et)
    return ets, reports


NEW_TENSORS = ('gate.weight', 'gate.bias', 'gain', 'readout', 'key_scale', 'rate', 'write', '_extra_state')


def et_state(model):
    """Only the new ET tensors (and per-layer phi choice) of a converted model; teacher weights are not stored."""
    return {f'{name}.{k}': v for name, mod in model.named_modules() if isinstance(mod, ETAttention)
            for k, v in mod.state_dict().items() if k in NEW_TENSORS}


def load_et_state(model, state):
    """Inverse of et_state for a model whose ET modules are already installed (same exact set)."""
    mods = {name: mod for name, mod in model.named_modules() if isinstance(mod, ETAttention)}
    for name, mod in mods.items():
        own = {k[len(name) + 1:]: v for k, v in state.items() if k.startswith(name + '.')}
        missing = set(NEW_TENSORS) - set(own)
        if missing:
            raise KeyError(f'{name}: missing {sorted(missing)}')
        mod.load_state_dict(own, strict=False)
    if len({k.rsplit('.', 1)[0].removesuffix('.gate') for k in state}) != len(mods):
        raise ValueError('state and model have different sets of ET modules')
    return model


def save_et_safetensors(model, path):
    """et_state(model) as safetensors: tensors in the file, the per-module extra state (mass_phi, rule, kernel, shared,
    prefix) as JSON in the metadata key 'et_extra_state'."""
    from safetensors.torch import save_file
    state = et_state(model)
    extra = {k[:-len('._extra_state')]: v for k, v in state.items() if k.endswith('._extra_state')}
    tensors = {k: v.detach().cpu().contiguous() for k, v in state.items() if not k.endswith('._extra_state')}
    save_file(tensors, str(path), metadata={'format': 'et-v1', 'et_extra_state': json.dumps(extra, sort_keys=True)})


def load_et_safetensors(path):
    """Read an et_state.safetensors file into the et_state format accepted by load_et_vit / load_et_dit /
    load_et_sd35 (tensors plus '<module>._extra_state' dicts)."""
    from safetensors import safe_open
    from safetensors.torch import load_file
    state = load_file(str(path))
    with safe_open(str(path), 'pt') as f:
        meta = f.metadata() or {}
    if 'et_extra_state' not in meta:
        raise ValueError(f'{path}: no et_extra_state metadata (not an ET state file)')
    for name, extra in json.loads(meta['et_extra_state']).items():
        state[f'{name}._extra_state'] = extra
    return state


def read_et_state(path):
    """et_state from a .safetensors file or a torch .pt file."""
    if str(path).endswith('.safetensors'):
        return load_et_safetensors(path)
    return torch.load(path, map_location='cpu', weights_only=True)
