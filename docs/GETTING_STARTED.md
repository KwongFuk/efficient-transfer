# Getting started

## Installation

```bash
git clone https://github.com/KwongFuk/efficient-transfer.git && cd efficient-transfer
pip install -r requirements.txt          # torch, triton, timm; diffusers / transformers only for DiT and SD3.5
```

The fused kernels need a CUDA GPU and Triton. Conversion, the reference operator and the
tests also run on CPU. The official DiT code imports `timm.models.vision_transformer` with keyword
arguments that timm 0.4.12 lacks; use a separate environment with a recent timm (`pip install "timm>=0.9"`)
for the DiT scripts. The SD3.5 data preparation also needs `pyarrow` and `huggingface_hub`.

## Image classification (timm ViT / DeiT)

```bash
python scripts/convert_vit.py --model deit_small_patch16_224 \
  --calib /path/to/imagenet/train --num-images 1024 \
  --val /path/to/imagenet/val --out deit_s_et.pt --fast
```

- `--calib` is a directory of training images (a seeded random subset is used) or a list file.
  Labels are never read for calibration.
- `--val` is an ImageFolder directory or a list file with labels.
- Defaults are the paper setting: NAT 7&times;7 window, 32 shared keys, rule `global`,
  2 refinement rounds, all layers fitted on the teacher's own inputs.
- `--load deit_s_et.pt` evaluates a saved state instead of converting again.
- `--fast` evaluates with the fused Triton kernels (`et.fast.to_fast`).

Speed of the softmax model and its conversion (initial parameters are enough for timing):

```bash
python scripts/benchmark_vit.py --model deit_base_patch16_384 --res 384 512 768 --dtype fp32
```

## Class-conditional generation (DiT-XL/2)

```bash
git clone https://github.com/facebookresearch/DiT        # models.py, diffusion/
python scripts/convert_dit.py --dit-repo DiT --checkpoint DiT-XL-2-256x256.pt \
  --vae stabilityai/sd-vae-ft-mse --train /path/to/imagenet/train --out dit_xl2_et.pt
```

Calibration uses 384 training images, each VAE-encoded, noised at 4 stratified timesteps and
paired with its label and with the null label (3,072 samples). Layers are fitted in order on
the partially converted model. In your own code, install the state into the official DiT model
with `et.dit.load_et_dit(model, state)`, optionally followed by `et.fast.to_fast(model)`.

**LoRA recovery** (the 250- and 1000-update rows):

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 python scripts/train_dit_lora.py --dit-repo DiT \
  --checkpoint DiT-XL-2-256x256.pt --et-state dit_xl2_et.pt --train /path/to/imagenet/train --out runs/dit_lora
```

- Rank-8 LoRA (A orthonormal, B = 0) on `attn.qkv` (one pair each for q, k, v), the attention output
  projection, `mlp.fc1` and `mlp.fc2` of all 28 blocks, trained together with the new ET tensors
  (gate, gain, readout): 7,484,288 trainable values. Everything else stays frozen.
- DiT's diffusion loss (noise MSE + variational bound, uniform timesteps) with its 10% class-label dropout;
  sd-vae-ft-mse posterior samples scaled by 0.18215; ADM center crop and horizontal flip.
- AdamW, learning rate 1e-4 (constant), weight decay 0; global batch 256 accumulated over micro-batches
  of 16 with BF16 autocast; no EMA. One shuffled pass over the ImageNet training set with one image per
  class held out (1,280,167 images); `--steps 5001` runs the whole pass.
- The learning rate is constant, so the 250- and 1000-update states of one run (`step-0000250/`,
  `step-0001000/`) are both paper checkpoints. Each holds `lora.safetensors` (LoRA factors) and
  `et_state.safetensors` (trained ET tensors), the format of the released weights. A rolling
  `checkpoint-latest.pt` makes the run resumable.
- `--teacher` (instead of `--et-state`) trains the same LoRA on the softmax teacher (control rows).

**FID-50K samples** (DiT5 protocol: 250 DDPM steps, CFG 1.5, labels balanced over the 1,000 classes,
groups of 16 images with one generator each, float32 without TF32):

```bash
python scripts/sample_dit.py --dit-repo DiT --checkpoint DiT-XL-2-256x256.pt --et-state runs/dit_lora/step-0001000/et_state.safetensors \
  --lora runs/dit_lora/step-0001000/lora.safetensors --num-shards 8 --shard 0 --out samples/dit_et_lora1000
python scripts/sample_dit.py --merge --out samples/dit_et_lora1000     # samples.npz for the ADM evaluator
```

Omit `--lora` for the zero-update model and `--et-state` for the teacher. The LoRA factors are merged into
the frozen weights before sampling. FID-50K and IS use the ADM evaluation suite (guided-diffusion
`evaluations/evaluator.py`) with the `VIRTUAL_imagenet256_labeled.npz` reference batch.

## Text-to-image generation (Stable Diffusion 3.5 Medium)

```bash
python scripts/convert_sd35.py --model stabilityai/stable-diffusion-3.5-medium \
  --data captions.jsonl --out sd35_et.pt
```

`--data` holds JSON lines `{"image": path, "caption": text}` of training images, never
benchmark prompts. The paper setting uses 32 images at 1024&times;1024, 4 noise levels each and
the empty-prompt branch (256 samples). The converted modules are the image-only attention of
blocks 0&ndash;12 and the joint attention of blocks 19&ndash;23. Calibration runs in float32 on one
80 GB GPU.

**LoRA recovery** (the 800-update rows):

```bash
python scripts/prepare_sd35_data.py --rows configs/sd35_lora_rows.txt --out-dir data/sd35_lora
python scripts/train_sd35_lora.py --et-state sd35_et.pt --manifest data/sd35_lora/manifest.jsonl --out runs/sd35_lora
```

- Data: 51,200 image-caption pairs of `lehduong/flux_generated` (revision `891b234`), listed in
  `configs/sd35_lora_rows.txt` as `<parquet shard>:<row>` in training order; each update takes the next 64
  rows (each pair is used once). Images: short side resized to 1024 (bicubic), center crop.
- Rank-8 LoRA on every attention and feed-forward Linear of the 24 blocks (336 matrices; the context query
  projection of the last block is skipped because its output is discarded), trained together with the new
  ET tensors: 14,156,640 trainable values in float32, transformer weights in BF16.
- Flow-matching loss of SD3: logit-normal timestep indices into the shift-3 schedule,
  x<sub>t</sub> = (1 &minus; &sigma;) z + &sigma; &epsilon;, unweighted MSE to &epsilon; &minus; z; no caption dropout.
- AdamW, learning rate 1e-5 (constant), weight decay 1e-4, gradient clipping 1.0; global batch 64
  accumulated over micro-batches of 4 with BF16 autocast and gradient checkpointing; 800 updates; no EMA.
  The micro-batch only changes memory (micro-batch 4 needs a 141 GB GPU; use 2 or 1 on 80 GB GPUs).
- `--teacher` trains the same LoRA on the softmax teacher (control row).

**GenEval / DPG-Bench images** (1024&times;1024, 28 steps, guidance 3.5, empty negative prompt, 4 images per
prompt; the initial noise of every image is fixed by the benchmark, prompt id, replica and seed, so all
models share it):

```bash
python scripts/sample_sd35.py --benchmark geneval --prompts geneval/prompts/evaluation_metadata.jsonl \
  --et-state runs/sd35_lora/step-0000800/et_state.safetensors \
  --lora runs/sd35_lora/step-0000800/lora.safetensors --out samples/sd35_et_lora/geneval
python scripts/sample_sd35.py --benchmark dpg --prompts ELLA/dpg_bench/prompts \
  --et-state runs/sd35_lora/step-0000800/et_state.safetensors \
  --lora runs/sd35_lora/step-0000800/lora.safetensors --out samples/sd35_et_lora/dpg
```

Use `--shard i --shards n` to split the prompts over several GPUs. The outputs follow the layouts read by
the official GenEval and DPG-Bench evaluation code.

**Latency** (float32 weights, SDPA math backend, TF32 off, 28 guided steps at batch 1, prompts pre-encoded,
denoising only, mean of 2 timed runs after one warm-up; the ET attention core runs in BF16 in the fused kernel):

```bash
python scripts/benchmark_sd35.py --res 1024 2048
```

```python
import torch
from diffusers import StableDiffusion3Pipeline
from et.sd35 import load_et_sd35
from et.fast import to_fast

pipe = StableDiffusion3Pipeline.from_pretrained('stabilityai/stable-diffusion-3.5-medium').to('cuda')
load_et_sd35(pipe.transformer, torch.load('sd35_et.pt'))
to_fast(pipe.transformer)    # with LoRA: et.lora.merge_lora(pipe.transformer) first
image = pipe('a red fox sitting in fresh snow', height=1024, width=1024, num_inference_steps=28).images[0]
```

## Released weights

Each folder holds `et_state.safetensors` (the new ET tensors; per-module settings in the file metadata) and, for
LoRA-recovered models, `lora.safetensors` (`<linear>.lora_A.weight` / `.lora_B.weight`, W += B @ A; the DiT qkv
update is one block-diagonal rank-24 pair). Merge the LoRA file into the teacher first, then install ET:

```python
from et.convert import load_et_safetensors
from et.lora import merge_lora
from et.dit import load_et_dit

merge_lora(model, 'dit_xl2/et_lora1000/lora.safetensors')                 # official DiT-XL/2 teacher
load_et_dit(model, load_et_safetensors('dit_xl2/et_lora1000/et_state.safetensors'))
```

SD3.5 uses `et.sd35.load_et_sd35(pipe.transformer, ...)` the same way, and classifiers `et.vit.load_et_vit(model,
state, shared=...)` (32 shared keys; 142 for DeiT-B@384). DeiT-B@384 at 512&sup2; / 768&sup2;: resample the
position embedding first with `et.vit.resize_pos_embed(model, size)` (plain bicubic, as used for the released
states; timm's `img_size=` argument resamples differently) and evaluate with a full-image crop
(`scripts/convert_vit.py --model deit_base_patch16_384 --img-size 768 --crop-pct 1.0 --shared 142 --load ...`).
`tests/test_release_weights.py` checks the downloaded folders (`ET_WEIGHTS=/path/to/weights`).

## Tests

```bash
python tests/test_et.py                               # operator and calibration checks (CPU, float64)
python tests/test_lora.py                             # LoRA recovery: start point, save / load, merge, targets
ET_WEIGHTS=/path/to/weights DIT_REPO=DiT python tests/test_release_weights.py   # released weight folders
TRITON_INTERPRET=1 python tests/test_fast_kernels.py  # fused kernels vs. the reference operator (CPU)
```

## Storage

Set the cache variables (`HF_HOME`, `TORCH_HOME`) to a disk with enough space before
downloading DiT or SD3.5 weights.
