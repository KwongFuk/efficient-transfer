# Third-party models and code

This repository contains only the ET code (MIT, see [LICENSE](LICENSE)). It does not redistribute any
pretrained teacher. Teachers and libraries are downloaded from their official sources and are governed by
their own licenses.

| Component | Used for | Source | License |
|---|---|---|---|
| DeiT checkpoints (via timm) | classification teachers | https://github.com/facebookresearch/deit | Apache-2.0 |
| timm | ViT/DeiT model definitions | https://github.com/huggingface/pytorch-image-models | Apache-2.0 |
| DiT-XL/2 | class-conditional generation teacher | https://github.com/facebookresearch/DiT | CC-BY-NC 4.0 |
| sd-vae-ft-mse | DiT latent autoencoder | https://huggingface.co/stabilityai/sd-vae-ft-mse | MIT |
| Stable Diffusion 3.5 Medium | text-to-image teacher | https://huggingface.co/stabilityai/stable-diffusion-3.5-medium | Stability AI Community License |
| diffusers, transformers, accelerate | SD3.5 pipeline | https://github.com/huggingface | Apache-2.0 |
| Triton | fused kernels | https://github.com/triton-lang/triton | MIT |
| PyTorch | everything | https://github.com/pytorch/pytorch | BSD-3-Clause |

ET weights released in the Model Zoo contain only the new ET tensors. Using them requires the
corresponding teacher, and the teacher's license applies to the combined model (for example, the
Stability AI Community License for SD3.5-Medium and CC-BY-NC 4.0 for DiT-XL/2).
