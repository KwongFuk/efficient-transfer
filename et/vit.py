"""ET conversion of timm ViT / DeiT classifiers (layers calibrated independently on teacher inputs)."""
import torch
import torch.nn.functional as F

from .attention import ETViTAttention
from .convert import convert, load_et_state


def num_prefix_tokens(model):
    """CLS (+ distillation) tokens that keep full softmax; 0 for GAP models."""
    n = getattr(model, 'num_prefix_tokens', None)
    if n is None:
        n = int(getattr(model, 'cls_token', None) is not None) + int(getattr(model, 'dist_token', None) is not None)
    return n


def _sites(model, kernel, shared, rule, impl):
    teacher = [blk.attn for blk in model.blocks]
    p = num_prefix_tokens(model)
    make = lambda i, attn: ETViTAttention(attn, kernel, shared, p, rule, impl)
    install = lambda i, et: setattr(model.blocks[i], 'attn', teacher[i] if et is None else et)
    return teacher, make, install


@torch.no_grad()
def convert_vit(model, images, kernel=7, shared=32, rule='global', rounds=2, microbatch=64, sequential=False,
                impl='dense', log=print):
    """Convert every attention layer of `model` (in place) from unlabeled `images` [n, 3, H, W]."""
    model.eval()
    teacher, make, install = _sites(model, kernel, shared, rule, impl)
    batches = images.split(microbatch)
    return convert(teacher, make, install, model, batches, sequential=sequential, rounds=rounds, mb=microbatch, log=log)


def load_et_vit(model, state, kernel=7, shared=32, rule='global', impl='dense'):
    """Install ET modules into a teacher ViT and load a saved ET state (from et.convert.et_state)."""
    teacher, make, install = _sites(model, kernel, shared, rule, impl)
    for i, attn in enumerate(teacher):
        install(i, make(i, attn))
    return load_et_state(model, state)


@torch.no_grad()
def resize_pos_embed(model, size):
    """Run a timm ViT / DeiT at size x size: bicubic interpolation (F.interpolate, align_corners=False, no
    antialiasing) of the patch position embedding to the new grid; prefix rows (CLS / distillation) unchanged.
    This is the resampling used for the DeiT-B@384 states at 512 and 768 (timm's create_model(img_size=...) uses a
    different, antialiased resampler and gives slightly different numbers). Call it before conversion or loading."""
    pe, patch = model.pos_embed, model.patch_embed
    step = patch.patch_size[0] if isinstance(patch.patch_size, (tuple, list)) else patch.patch_size
    new = size // step
    if new * new == patch.num_patches:
        return model
    prefix, old = pe.shape[1] - patch.num_patches, int(round(patch.num_patches ** .5))
    grid = pe[:, prefix:].reshape(1, old, old, -1).permute(0, 3, 1, 2)
    grid = F.interpolate(grid, size=(new, new), mode='bicubic', align_corners=False)
    grid = grid.permute(0, 2, 3, 1).reshape(1, new * new, -1)
    model.pos_embed = torch.nn.Parameter(torch.cat([pe[:, :prefix], grid], 1), requires_grad=pe.requires_grad)
    patch.img_size, patch.grid_size, patch.num_patches = (size, size), (new, new), new * new
    return model


def eval_transform(size=224, crop_pct=0.875):
    """DeiT evaluation preprocessing: bicubic resize to size / crop_pct, center crop, ImageNet normalization."""
    from torchvision import transforms
    return transforms.Compose([
        transforms.Resize(int(size / crop_pct), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(size), transforms.ToTensor(),
        transforms.Normalize((.485, .456, .406), (.229, .224, .225))])
