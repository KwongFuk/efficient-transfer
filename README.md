<div align="center">

<img src="docs/static/logo.png" height="72" alt="ET logo">

# ET: Efficient Transfer from Softmax to Hybrid Attention

Guangfu Guo<sup>1,5,&dagger;</sup>, Xiaoqian Lu<sup>2,&dagger;</sup>, Linsey Pang<sup>3</sup>, Weiran Yao<sup>4</sup>, Haolin Chen<sup>4</sup>, Long Cheng<sup>1,*</sup>, Kunpeng Liu<sup>1,5,*</sup>

<sup>1</sup>Clemson University &nbsp; <sup>2</sup>University of Ottawa &nbsp; <sup>3</sup>PayPal &nbsp; <sup>4</sup>actAVA AI &nbsp; <sup>5</sup>CLAIM Lab
<br><sup>&dagger;</sup>Equal contribution &nbsp; <sup>*</sup>Corresponding authors

[Project page](https://kwongfuk.github.io/efficient-transfer/) &nbsp;|&nbsp; [Paper (arXiv)](https://arxiv.org/abs/2611.31770) &nbsp;|&nbsp; [Model Zoo](#model-zoo)

</div>

<p align="center">
  <img src="docs/static/method.png" width="100%" alt="ET overview">
</p>

Converting a pretrained softmax Transformer to efficient attention usually loses accuracy, and
recovering it needs costly fine-tuning. **ET** replaces every softmax attention layer of a pretrained
vision Transformer with a hybrid attention layer, keeps all pretrained weights, and fits only the few new
parameters without gradients:

- **Mean-anchored hybrid attention.** Each query attends exactly to a k&times;k local window and a few
  shared keys. All other positions are represented by their exact value mean plus a correction read from
  one scan-free global state, and a mass gate mixes the two branches. The cost is linear in sequence length.
- **Gradient-free calibration.** Only a gate, a gain and a readout per layer are new. They are fitted by
  alternating closed-form least squares on a few unlabeled images, with no labels and no backpropagation.
- **Fused Triton kernels** for ViT/DiT and SD3.5 layers, used for all speed numbers.

## Results

**ImageNet-1K classification** (top-1, no gradient updates)

| Model | Teacher | T&#8309;, 1 epoch | ET, 0 updates | FLOPs (ET / teacher) |
|---|---|---|---|---|
| DeiT-S | 79.83 | 73.68 | **79.64** | 4.63G / 4.60G |
| DeiT-B | 81.80 | 77.30 | **81.55** | 17.64G / 17.56G |

At 768&sup2; (DeiT-B@384), ET is 3.59 points above one-epoch T&#8309; at comparable inference FLOPs and
needs 29% fewer MACs than the softmax teacher.

**Generation**

| Model | Setting | Result |
|---|---|---|
| DiT-XL/2, ImageNet 256&sup2; | ET, 0 / 250 / 1000 LoRA updates | FID-50K 5.61 / 2.59 / 2.36 (teacher 2.27; teacher + same LoRA 2.35 / 2.26) |
| SD3.5-Medium, 1024&sup2; | ET, no gradient updates | GenEval 0.67 (teacher 0.67), DPG-Bench 84.04 (teacher 84.16), 0.73 A100 GPU-hours |
| SD3.5-Medium, 1024&sup2; | ET + 800 LoRA updates | GenEval 0.71, DPG-Bench 85.07 |
| SD3.5-Medium latency | 28 steps | 1.39&times; faster at 1024&sup2;, 1.68&times; at 2048&sup2; |

All LoRA runs use rank 8, a constant learning rate and no EMA (DiT-XL/2: 1e-4; SD3.5-Medium: 1e-5 with
weight decay 1e-4 and gradient clipping 1.0). The released DiT-XL/2 weights are an EMA average (FID-50K
2.27); the same LoRA recipe applied to the teacher gives 2.35 after 250 updates and 2.26 after 1000, and
ET-LoRA is compared with these at equal updates.

<p align="center">
  <img src="docs/static/efficiency.png" width="85%" alt="FLOPs and latency versus resolution">
</p>

## Installation

```bash
git clone https://github.com/KwongFuk/efficient-transfer.git && cd efficient-transfer
conda create -n et python=3.10 -y && conda activate et
pip install -r requirements.txt     # or: pip install -e .[fast,generation]
```

The fused kernels need a CUDA GPU and Triton. Conversion, the reference operator and the tests also run
on CPU.

## Image classification

```bash
# convert DeiT-S with 1024 unlabeled training images, then evaluate on ImageNet val
python scripts/convert_vit.py --model deit_small_patch16_224 \
  --calib /path/to/imagenet/train --num-images 1024 \
  --val /path/to/imagenet/val --out deit_s_et.pt --fast

# speed: softmax vs. ET with the fused kernels
python scripts/benchmark_vit.py --model deit_base_patch16_384 --res 384 512 768 --dtype fp32
```

In Python:

```python
import timm
from et.vit import convert_vit
from et.fast import to_fast

model = timm.create_model('deit_small_patch16_224', pretrained=True).cuda()
convert_vit(model, images)   # images: [n, 3, 224, 224] unlabeled, preprocessed
to_fast(model)               # fused Triton kernels for inference
```

## Image generation

DiT-XL/2 and SD3.5-Medium conversion (`scripts/convert_dit.py`, `scripts/convert_sd35.py`), LoRA
recovery, sampling and evaluation are described in [docs/GETTING_STARTED.md](docs/GETTING_STARTED.md).

**LoRA recovery (optional).** Rank-8 LoRA on the inherited attention and MLP projections, trained together
with the new ET tensors; the frozen weights, data order and seeds follow the runs behind the tables.

```bash
# DiT-XL/2: one run gives the 250- and 1000-update states (constant learning rate), one 80 GB GPU
CUBLAS_WORKSPACE_CONFIG=:4096:8 python scripts/train_dit_lora.py --dit-repo DiT \
  --checkpoint DiT-XL-2-256x256.pt --et-state dit_xl2_et.pt --train /path/to/imagenet/train --out runs/dit_lora
python scripts/sample_dit.py --dit-repo DiT --checkpoint DiT-XL-2-256x256.pt \
  --et-state runs/dit_lora/step-0001000/et_state.safetensors --lora runs/dit_lora/step-0001000/lora.safetensors \
  --out samples/dit_et_lora1000                                           # FID-50K samples

# SD3.5-Medium: 800 updates of 64 image-caption pairs at 1024x1024
python scripts/prepare_sd35_data.py --rows configs/sd35_lora_rows.txt --out-dir data/sd35_lora
python scripts/train_sd35_lora.py --et-state sd35_et.pt --manifest data/sd35_lora/manifest.jsonl --out runs/sd35_lora
python scripts/sample_sd35.py --benchmark geneval --prompts geneval/prompts/evaluation_metadata.jsonl \
  --et-state runs/sd35_lora/step-0000800/et_state.safetensors \
  --lora runs/sd35_lora/step-0000800/lora.safetensors --out samples/sd35_et_lora/geneval
```

`--teacher` (instead of `--et-state`) trains the same LoRA on the softmax teacher for the control rows.
SD3.5 latency (teacher vs. ET with the fused kernels): `python scripts/benchmark_sd35.py --res 1024 2048`.

## Model Zoo

Only the new ET tensors are stored (1.3 MB for DeiT-S); the pretrained teacher is loaded from its
official source.
Files: `et_state.safetensors` (load with `et.convert.load_et_safetensors` and `load_et_vit` / `load_et_dit` /
`load_et_sd35`) and, for LoRA rows, `lora.safetensors` (merge into the teacher first with
`et.lora.merge_lora(model, path)`); see [docs/GETTING_STARTED.md](docs/GETTING_STARTED.md#released-weights).

All weights: [huggingface.co/guo925658/efficient-transfer](https://huggingface.co/guo925658/efficient-transfer).

| Model | Teacher | Setting | Metric | Download |
|---|---|---|---|---|
| ET DeiT-S | DeiT-S | 0 updates | 79.64 top-1 | [deit_s](https://huggingface.co/guo925658/efficient-transfer/tree/main/deit_s) |
| ET DeiT-B | DeiT-B | 0 updates | 81.55 top-1 | [deit_b](https://huggingface.co/guo925658/efficient-transfer/tree/main/deit_b) |
| ET DeiT-B@384 | DeiT-B@384 | 0 updates, 191 exact keys | 82.74 / 81.94 / 76.93 top-1 at 384&sup2; / 512&sup2; / 768&sup2; | [deit_b384](https://huggingface.co/guo925658/efficient-transfer/tree/main/deit_b384) |
| ET DiT-XL/2 | DiT-XL/2 256&sup2; | 0 updates | FID-50K 5.61 | [et_0updates](https://huggingface.co/guo925658/efficient-transfer/tree/main/dit_xl2/et_0updates) |
| ET DiT-XL/2 | DiT-XL/2 256&sup2; | 250 / 1000 LoRA updates | FID-50K 2.59 / 2.36 | [et_lora250](https://huggingface.co/guo925658/efficient-transfer/tree/main/dit_xl2/et_lora250), [et_lora1000](https://huggingface.co/guo925658/efficient-transfer/tree/main/dit_xl2/et_lora1000) |
| ET SD3.5-Medium | SD3.5-Medium | 0 updates | GenEval 0.67, DPG-Bench 84.04 | [et_0updates](https://huggingface.co/guo925658/efficient-transfer/tree/main/sd35_medium/et_0updates) |
| ET SD3.5-Medium | SD3.5-Medium | 800 LoRA updates | GenEval 0.71, DPG-Bench 85.07 | [et_lora800](https://huggingface.co/guo925658/efficient-transfer/tree/main/sd35_medium/et_lora800) |

Weights derived from DiT-XL/2 are non-commercial (CC-BY-NC-4.0) and those derived from SD3.5-Medium follow
the Stability AI Community License.

## How it works in code

**Operator** (`et/attention.py`). For each head and patch query *i*, the exact set gets ordinary softmax:
special tokens (CLS, or the text tokens of SD3.5), the k&times;k neighborhood window around *i*, and *s*
shared keys (top-*s* by k<sub>j</sub>&middot;q&#772;, chosen per image and head). The remaining positions are
replaced by their exact value mean plus a correction read from one scan-free global state
S<sub>h</sub> = &Sigma;<sub>j</sub> k&#771;<sub>j</sub> [v<sub>j</sub>; 1]<sup>T</sup> (centered, &ell;<sub>2</sub>-normalized keys), scaled by a gain
&gamma;<sub>h</sub> and a readout P<sub>h</sub>. A mass gate mixes the two branches, and the frozen W<sub>o</sub> follows.
Default NAT7+32 (k = 7, s = 32). `impl='dense'` builds N&times;N masks (used for calibration);
`impl='sparse'` gathers only the visible keys and is linear in N. Both give the same numbers.

**Calibration** (`et/calibrate.py`), per layer from cached inputs and teacher outputs:
1. set the key scale from key statistics;
2. initialize the gate by ridge regression for each remote-mass proxy (count, mean key, ELU+1) and keep the best;
3. fit the gain by weighted least squares;
4. fit the readout by ridge regression with an identity prior through W<sub>o</sub>;
5. run two refinement rounds of output-optimal gates, gate refit and readout refit, keeping a step only if the
   layer's relative error drops.

Classifiers and SD3.5 calibrate every layer on the teacher's own inputs; DiT calibrates layers in order on
the partially converted model.

## Repository

| Path | Contents |
|---|---|
| `et/attention.py` | ET attention operator (reference implementation, dense and sparse exact branch) |
| `et/calibrate.py` | closed-form alternating least-squares calibration of one layer |
| `et/convert.py` | model-agnostic layer-by-layer conversion driver |
| `et/vit.py`, `et/dit.py`, `et/sd35.py` | adapters for timm ViT/DeiT, DiT and SD3.5 Medium |
| `et/lora.py` | optional LoRA recovery: adapters, trainable set, optimizer, save / load, merge |
| `et/fast.py` | switches converted layers to the fused kernels |
| `et/kernels/` | Triton kernels: `vit_kernel.py` (ViT/DiT), `sd35_kernel.py` (SD3.5 image rows) |
| `scripts/` | conversion, LoRA recovery, sampling, evaluation and benchmark entry points |
| `configs/` | the ordered SD3.5 LoRA training rows |
| `tests/` | operator, calibration and save/load checks (`test_et.py`); fused kernels vs. the reference operator (`test_fast_kernels.py`); LoRA recovery (`test_lora.py`); released weight folders (`test_release_weights.py`) |
| `docs/` | getting started and the project page |

Tests run on CPU:

```bash
python tests/test_et.py                               # about 1 minute
python tests/test_lora.py                             # LoRA recovery, about 15 seconds
ET_WEIGHTS=/path/to/weights python tests/test_release_weights.py   # downloaded weight folders (skips if absent)
TRITON_INTERPRET=1 python tests/test_fast_kernels.py  # Triton interpreter
```

## Citation

```bibtex
@article{guo2026et,
  title  = {ET: Efficient Transfer from Softmax to Hybrid Attention},
  author = {Guo, Guangfu and Lu, Xiaoqian and Pang, Linsey and Yao, Weiran and
            Chen, Haolin and Cheng, Long and Liu, Kunpeng},
  journal = {arXiv preprint arXiv:2611.31770},
  year   = {2026}
}
```

## License

MIT, see [LICENSE](LICENSE). Pretrained teachers (DeiT, DiT, Stable Diffusion 3.5) are downloaded from
their official sources and keep their own licenses; see [THIRD_PARTY.md](THIRD_PARTY.md).
