<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img src="assets/logo.svg" alt="ScaleEarth" width="460">
  </picture>
</p>

<h2 align="center">[ICLR 27] One Adapter, Every Resolution</h2>
<p align="center"><b>GSD-Conditioned Hierarchical Low-Rank Adaptation for Remote Sensing VLMs</b></p>

<p align="center">
  Song Zhang<sup>*</sup> · <a href="https://github.com/ForeverBlue816">Yanlong Chen</a><sup>*†</sup> · Yining Chen · Xiaowei Zhang · Yawei Li<sup>†</sup><br>
  <sub><sup>*</sup> Equal contribution &nbsp;·&nbsp; <sup>†</sup> Corresponding authors</sub>
</p>

<p align="center">
  <a href="https://openreview.net/forum?id=Tq9jZdZ0rt" title="View ScaleEarth on OpenReview"><img alt="ICLR 2027 Accepted" src="https://img.shields.io/badge/ICLR_2027-Accepted-16834A?labelColor=253858"></a>
  <a href="https://arxiv.org/abs/2605.07562"><img alt="arXiv 2605.07562" src="https://img.shields.io/badge/arXiv-2605.07562-B31B1B?logo=arxiv&logoColor=white"></a>
  <a href="https://huggingface.co/ForeverBlue/ScaleEarth"><img alt="Model · ForeverBlue/ScaleEarth" title="ForeverBlue/ScaleEarth" src="https://img.shields.io/badge/Model-ScaleEarth-2F9BD6?logo=huggingface&logoColor=white"></a>
  <a href="https://huggingface.co/datasets/ForeverBlue/GeoScale-VQA"><img alt="Dataset" src="https://img.shields.io/badge/Dataset-GeoScale--VQA-A5DC69?logo=huggingface&logoColor=white"></a>
  <a href="https://huggingface.co/collections/ForeverBlue/scaleearth-6b1634db069e2e5599b3142c"><img alt="Collection" src="https://img.shields.io/badge/Collection-ScaleEarth-FFD21E?logo=huggingface&logoColor=white"></a>
  <a href="LICENSE"><img alt="MIT licence" src="https://img.shields.io/badge/License-MIT-lightgrey"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#demo">Demo</a> ·
  <a href="docs/TUTORIAL.md">Tutorial</a> ·
  <a href="#method">Method</a> ·
  <a href="#results">Results</a> ·
  <a href="#data">Data</a> ·
  <a href="#training">Training</a> ·
  <a href="#citation">Citation</a> ·
  <a href="#contact">Contact</a>
</p>

<p align="center">
  🎉 <b>News</b> (Dec 17, 2026) &nbsp;·&nbsp; ScaleEarth has been accepted to <b><a href="https://openreview.net/forum?id=Tq9jZdZ0rt">ICLR 2027</a></b>!
</p>

<p align="center"><a href="assets/figures/fig1.pdf"><img src="assets/figures/fig1.svg" alt="Three paradigms for handling resolution in remote sensing VLMs" width="100%"></a></p>

Remote sensing imagery spans ground sampling distances (GSD) from centimetres to tens of metres. A general VLM ignores
the GSD, and writing it into the prompt changes no parameter. **ScaleEarth** conditions a single LoRA on the continuous
scalar `s = log10(GSD)`, and estimates `s` from the image when the metadata is missing.

<table align="center">
  <tr>
    <td align="center" width="25%"><h3>59.4</h3><sub>XLRS-Bench<br>average over 13 sub-tasks</sub></td>
    <td align="center" width="25%"><h3>40.71</h3><sub>OmniEarth-Bench<br>mean over seven spheres</sub></td>
    <td align="center" width="25%"><h3>1.49 M</h3><sub>QA pairs in GeoScale-VQA<br>each with its GSD</sub></td>
    <td align="center" width="25%"><h3>1 adapter</h3><sub>for 0.1 m aerial to 10 m satellite<br>with or without metadata</sub></td>
  </tr>
</table>

## Quick start

```bash
git clone https://github.com/deep-efficiency-ntu/ScaleEarth.git && cd ScaleEarth
conda create -n scaleearth python=3.11 && conda activate scaleearth
pip install torch torchvision            # pick the wheel that matches your CUDA
pip install -r requirements.txt && pip install -e . --no-deps

hf download ForeverBlue/ScaleEarth --local-dir ckpt        # the official model
python -m scaleearth.infer --base_model ckpt --adapter ckpt/adapter \
    --image assets/demo/residential_0.15m.png --question "How many residential buildings are visible?"
```

Requires `transformers >= 4.57` (Qwen3-VL support). `flash-attn` is optional; without it the model uses PyTorch SDPA
attention. The [tutorial](docs/TUTORIAL.md) walks through inference, the Python API, the GSD sweep and training on your own data.

## Demo

`python examples/demo.py --base_model ckpt --adapter ckpt/adapter` asks the official model about four images at two scales.
No GSD is given; each caption shows the estimate of SSE-U next to the GSD of the sensor.

<table>
  <tr>
    <td align="center" width="230"><img src="assets/demo/residential_0.15m.png" width="210"><br><sub>Aerial image, 0.15 m<br>estimated by SSE-U: 0.21 m</sub></td>
    <td><b>Q:</b> Is there a residential building?<br><b>A:</b> yes<br><br><b>Q:</b> How many residential buildings are visible?<br><b>A:</b> 13<br><br><b>Q:</b> Describe this image in one sentence.<br><b>A:</b> A medium residential area with houses arranged neatly and some roads go through this area .</td>
  </tr>
  <tr>
    <td align="center" width="230"><img src="assets/demo/parking_0.15m.png" width="210"><br><sub>Aerial image, 0.15 m<br>estimated by SSE-U: 0.24 m</sub></td>
    <td><b>Q:</b> Is a parking lot present?<br><b>A:</b> yes<br><br><b>Q:</b> What is next to the parking lot?<br><b>A:</b> a road with many cars on it</td>
  </tr>
  <tr>
    <td align="center" width="230"><img src="assets/demo/coast_10m.png" width="210"><br><sub>Sentinel-2, 10 m<br>estimated by SSE-U: 10.95 m</sub></td>
    <td><b>Q:</b> Is there a water area?<br><b>A:</b> yes<br><br><b>Q:</b> Is it a rural or an urban area?<br><b>A:</b> rural</td>
  </tr>
  <tr>
    <td align="center" width="230"><img src="assets/demo/farmland_10m.png" width="210"><br><sub>Sentinel-2, 10 m<br>estimated by SSE-U: 11.83 m</sub></td>
    <td><b>Q:</b> Describe this image in one sentence.<br><b>A:</b> many pieces of farmlands are together .</td>
  </tr>
</table>

**Ultra-high resolution.** Two questions of XLRS-Bench on images the model did not see in training; the chosen option is in bold.

<table>
  <tr>
    <td align="center" width="330"><img src="assets/demo/uhr_harbour.jpg" width="310"><br><sub>Aerial image · 7,360 × 4,912 px<br>estimated by SSE-U: 0.12 m</sub></td>
    <td><b>Q:</b> How many boats are there in the entire picture?<br>(A) 3<br>(B) 5<br>(C) 4<br><b>(D) 7</b><br><br><b>A:</b> D</td>
  </tr>
  <tr>
    <td align="center" width="330"><img src="assets/demo/uhr_countryside.jpg" width="310"><br><sub>Aerial image, 0.5 m · 10,000 × 10,000 px<br>estimated by SSE-U: 0.51 m</sub></td>
    <td><b>Q:</b> Select the type of land marked with a red circle in the image.<br>(A) Stadium<br>(B) Ground Transportation Station<br><b>(C) Parking Lot or Garage</b><br>(D) Airport<br><br><b>A:</b> C</td>
  </tr>
</table>

Images: RSVQA-HR and RSVQA-LR (CC BY 4.0); XLRS-Bench, shown as thumbnails of the full-resolution files the model reads.

## Method

<p align="center"><a href="assets/figures/model.pdf"><img src="assets/figures/model.svg" alt="ScaleEarth two-stage training pipeline" width="100%"></a></p>

- **CS-HLoRA** gates the rank dimensions of one shared LoRA with sigmoid functions of `s`.
  The thresholds are initialised at object / structure / semantic scales and stay trainable.
- **SSE-U** is a heteroscedastic head on ViT features that estimates `s` with a calibrated
  uncertainty, so the model also works when the image has no GSD metadata.

```
ΔW(s) = (α_lora / r) · B · diag(h(s)) · A        h_k(s) = σ(α · (τ_k − s))        s = log10(GSD)

rank 0–10   object      τ = 0   active for GSD ≲ 1 m
rank 11–31  structure   τ = 1   active for GSD ≲ 10 m
rank 32–63  semantic    τ = 4   always active
```

<p align="center"><a href="assets/figures/fig4.pdf"><img src="assets/figures/fig4.svg" alt="CS-HLoRA gating: the gates h(s) and the active ranks at 0.1 m and at 20 m" width="100%"></a></p>

<details>
<summary><b>How one forward pass works</b></summary>

Training optimises `L = L_VLM(s_eff) + λ_gsd · L_nll` with the backbone frozen. Everything happens
in one forward pass:

1. The frozen ViT encodes the image once. Hooks mean-pool the pre-merger patch tokens of its
   third-last and second-last blocks.
2. SSE-U maps the pooled feature to `(μ, log σ²)`, a Gaussian over `s`. It is trained with the
   Gaussian NLL on samples whose GSD is known exactly.
3. The effective scale `s_eff` of each sample is resolved and written to the gates:

   | GSD annotation | training | inference |
   |---|---|---|
   | exact (`0.15`) | `log10(g)`; replaced by `μ` with probability `p_e2e = 0.2` | `log10(g)` |
   | range (`[0.3, 0.8]`) | uniform draw in `[log10 lo, log10 hi]` | log-midpoint |
   | unknown (`-1`) | `μ` | `μ` if `σ < 0.3`, else the 1 m fallback |

4. The LLM blocks run with CS-HLoRA on all attention (`q/k/v/o`) and FFN (`gate/up/down`)
   projections. The ViT and the projector are not adapted.

`λ_gsd` is 0.3 for the first 10% of steps and 0.1 afterwards. Each optimizer step is fed by a
`BalancedScaleSampler` window with at least 25% exact-GSD samples and at least two GSD tiers,
and one epoch draws every sample of the corpus.

</details>

## Results

Accuracy (%) reported in the [paper](https://arxiv.org/abs/2605.07562).

**XLRS-Bench.** Perception: OC to OSR; reasoning: AD to CCR.

| Model | OC | RC | OLUC | RLUC | OCC | OCL | OMS | OSR | AD | ECR | RP | RCCD | CCR | Avg. |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| GeoChat | 16.7 | 29.0 | 2.0 | 23.0 | 21.1 | 16.8 | 35.0 | 24.2 | 33.0 | 43.0 | 10.0 | – | 21.0 | 22.9 |
| GeoLLaVA-8K | 26.7 | 38.0 | 49.0 | 69.0 | 41.6 | 31.6 | 65.0 | 35.0 | 67.0 | 78.0 | 66.0 | 50.0 | 52.0 | 51.5 |
| GeoEyes | 38.3 | 40.0 | 24.0 | 73.5 | 59.5 | 66.1 | 68.3 | 32.2 | 77.0 | 80.0 | 56.0 | 40.0 | 50.0 | 54.2 |
| Claude 3.7 Sonnet | 27.6 | 22.7 | 17.4 | 68.4 | 30.5 | 29.9 | 63.6 | 27.6 | 64.8 | 78.4 | 34.5 | 27.8 | 32.6 | 40.5 |
| GPT-5.2 | 30.0 | 37.0 | 17.0 | 70.5 | 43.0 | 41.4 | 68.3 | 34.0 | 74.0 | 76.0 | 52.0 | 36.7 | 38.0 | 47.5 |
| InternVL3-78B | 23.3 | 49.0 | 33.0 | 74.0 | 42.5 | 37.4 | 66.7 | 30.0 | 76.0 | 81.0 | 40.0 | 45.0 | 42.0 | 49.2 |
| Qwen3-VL-8B | 21.7 | 50.0 | 26.0 | 81.5 | 46.6 | 43.1 | 66.7 | 30.4 | 74.0 | 79.0 | 37.0 | 43.3 | 51.0 | 50.0 |
| Qwen3-VL-235B-A22B | 61.7 | 82.5 | 38.6 | 36.7 | 44.0 | 39.0 | 38.9 | 49.0 | 73.0 | 82.0 | 37.8 | 33.3 | 48.0 | 51.1 |
| ScaleEarth (4-bit) | 41.7 | 52.3 | 44.8 | 78.6 | 56.2 | 53.4 | 66.1 | 39.7 | 75.2 | 81.6 | 57.3 | 49.1 | 50.2 | 57.4 |
| **ScaleEarth** | 42.8 | 54.3 | 46.0 | 81.9 | 57.3 | 55.2 | 68.7 | 40.9 | 77.3 | 83.4 | 58.8 | 52.9 | 52.7 | **59.4** |

**OmniEarth-Bench**, multiple choice, seven spheres.

| Model | Cross. | Atmo. | Litho. | Ocean. | Cryo. | Bio. | Human. | Avg. |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Claude 3.7 Sonnet | 30.68 | 24.72 | 28.15 | 23.12 | 54.46 | 31.21 | 11.18 | 29.07 |
| Gemini 2.0 | 16.93 | 20.83 | 38.94 | 16.94 | 58.52 | 20.83 | 23.74 | 28.10 |
| InternVL3-72B | 19.19 | 33.98 | 23.39 | 20.22 | 74.56 | 31.99 | 29.46 | 33.26 |
| LLaVA-OneVision-7B | 19.26 | 33.69 | 28.72 | 24.54 | 46.40 | 37.31 | 30.62 | 31.51 |
| Qwen3-VL-8B (backbone) | 18.42 | 21.55 | 26.31 | 19.74 | 43.18 | 22.06 | 18.93 | 24.31 |
| Stage 1 only | 28.74 | 26.91 | 32.40 | 24.06 | 41.55 | 28.83 | 25.62 | 29.73 |
| Stage 1 + standard LoRA | 33.51 | 29.40 | 35.18 | 26.74 | 39.62 | 30.97 | 28.45 | 31.98 |
| Stage 1 + GSD as text prompt | 34.25 | 30.18 | 36.04 | 27.30 | 39.81 | 31.55 | 29.07 | 32.60 |
| Stage 1 + LoRAMoE | 36.71 | 31.94 | 38.45 | 28.83 | 39.94 | 33.76 | 31.18 | 34.40 |
| Stage 1 + MoLE | 37.85 | 32.40 | 39.21 | 29.62 | 40.07 | 34.51 | 32.30 | 35.14 |
| Stage 1 + bucketed MoE-LoRA | 42.13 | 35.86 | 41.95 | 32.40 | 40.32 | 37.18 | 35.42 | 37.89 |
| **ScaleEarth** | 47.20 | 38.50 | 45.30 | 34.80 | 40.80 | 39.40 | 38.95 | **40.71** |

<details>
<summary><b>A qualitative example from the paper (GSD 0.4 m)</b></summary>

<p align="center"><img src="assets/qualitative_0.4m.png" alt="Qualitative comparison at GSD 0.4 m" width="80%"></p>

</details>

## Data

<p align="center"><a href="assets/figures/fig2.pdf"><img src="assets/figures/fig2.png" alt="GeoScale-VQA at a glance" width="75%"></a></p>

<p align="center"><a href="assets/figures/fig3.pdf"><img src="assets/figures/fig3.png" alt="GeoScale-VQA construction pipeline" width="100%"></a></p>

<p align="center"><sub>Top: the corpus at a glance. Bottom: how it is built. Click a figure for the PDF.</sub></p>

GeoScale-VQA is on Hugging Face: 🤗 [ForeverBlue/GeoScale-VQA](https://huggingface.co/datasets/ForeverBlue/GeoScale-VQA),
all annotation files. The images are downloaded from their original releases (table on the dataset page;
`scripts/slurm/download_assets.sh` fetches and lays them out).

```bash
hf download ForeverBlue/GeoScale-VQA --repo-type dataset --local-dir data/annotations
```

Every sample is one LLaVA-style conversation with a `gsd` field in metres per pixel:

```json
{"image": "RSVQA_HR/Data/12.tif",
 "conversations": [{"from": "human", "value": "<image>\nIs a nature reserve present?\nAnswer the question using a single word or phrase."},
                   {"from": "gpt", "value": "no"}],
 "source": "rsvqa_hr",
 "gsd": 0.15}
```

`gsd` is a positive number (exact), a `[lo, hi]` pair (range) or `-1` (unknown).

Stage 2 trains on the six sources of GeoScale-VQA, 1,489,916 QA pairs in total
([`configs/datasets_geoscale.json`](configs/datasets_geoscale.json)):

| Source | QA pairs | Images | GSD | Built with |
|---|---|---|---|---|
| RSVQA-HR, train + val | 728,183 | 7,279 | exact, 0.15 m | `tools/convert_rsvqa.py --dataset hr` |
| RSVQA-LR, train | 57,223 | 572 | exact, 10 m | `tools/convert_rsvqa.py --dataset lr` |
| RSVQA-xBEN, train (subsample) | 354,000 | 344,385 | exact, 10 m | `tools/convert_rsvqa.py --dataset xben` |
| MtSCCD-VQA | 193,548 | 64,516 | exact, 1.01 m | generated (Sec. 2.3 of the paper) |
| PatternNet-VQA | 76,845 | 25,615 | 0.1–4.7 m, exact or per-class range | generated (Sec. 2.3 of the paper) |
| GeoLLaVA-8K | 80,117 | 12,575 | 0.3–0.5 m exact, or a per-source range | `tools/prepare_geollava8k.py` |

Only training splits are used: the RSVQA test sets (HR test, HR test-Philadelphia, LR test) stay
out of the corpus. 91.5% of the samples carry an exact GSD and 8.5% a range.

```bash
# RSVQA-LR / HR / xBEN: official split files from Zenodo (records 6344334, 6344367, 5084904)
python tools/convert_rsvqa.py --dataset lr \
    --questions LR_split_train_questions.json --answers LR_split_train_answers.json \
    --output data/annotations/rsvqa_lr_train.json
python tools/convert_rsvqa.py --dataset hr \
    --questions USGS_split_train_questions.json USGS_split_val_questions.json \
    --answers   USGS_split_train_answers.json   USGS_split_val_answers.json \
    --output data/annotations/rsvqa_hr_trainval.json
python tools/convert_rsvqa.py --dataset xben \
    --questions RSVQAxBEN_split_train_questions.json --answers RSVQAxBEN_split_train_answers.json \
    --output data/annotations/rsvqa_xben_train.json

# GeoLLaVA-8K: ft3_whole_shuffle.json from the HF dataset initiacms/GeoLLaVA-Data
python tools/prepare_geollava8k.py --input ft3_whole_shuffle.json --output data/annotations/geollava8k.json

# validate annotations, and the images once they are on disk
python tools/check_data.py configs/datasets_geoscale.json --check-images --open 100
```

The converters are deterministic: the files they write must match
[`configs/annotations.sha256`](configs/annotations.sha256). The RSVQA converter streams the
multi-GB release files (under 1 GB of RAM for xBEN); for xBEN it draws a per-image-balanced
subsample in which every image contributes one question before any image contributes a second.
The GeoLLaVA-8K script recovers the source dataset of each sample from its image path, attaches
that source's GSD, and adds the missing `<image>` placeholder of the two-image change samples.

Expected image layout under the `data_path` of the dataset config:

```
<data_root>/RSVQA_HR/Data/<img_id>.tif            # Images.tar, Zenodo 6344367
<data_root>/RSVQA_LR/Images_LR/<img_id>.tif       # Images_LR.zip, Zenodo 6344334
<data_root>/RSVQAxBEN/Images/<img_id>.tif         # Images.zip, Zenodo 5084904
<data_root>/MtSCCD/MtSCCD_LUCD/{Train,Validation,Test}/...   # authors' release
<data_root>/PatternNet/images/<class>/<class>NNN.jpg
<data_root>/GeoLLaVA-8K/ft3_synthetic/...  DOTA/...  HRSCD/...  MiniFrance/...   # initiacms/GeoLLaVA-Data
```

## Training

<p align="center"><a href="assets/figures/fig_overview.pdf"><img src="assets/figures/fig_overview.svg" alt="Stage-2 joint training of CS-HLoRA and SSE-U: objective, losses, gates, calibration and per-module alpha" width="100%"></a></p>

<p align="center"><sub>Stage-2 joint training of CS-HLoRA and SSE-U (figure from the paper).</sub></p>

Set `base_model`, `dataset_config` and `output_dir` in
[`configs/stage2_geoscale.yaml`](configs/stage2_geoscale.yaml), or pass them on the command line
(the command line overrides the YAML):

```bash
# one GPU
python -m scaleearth.train --config configs/stage2_geoscale.yaml \
    --base_model /path/to/stage1 --output_dir runs/stage2

# several GPUs on one node (DDP)
torchrun --nproc_per_node 4 -m scaleearth.train --config configs/stage2_geoscale.yaml \
    --base_model /path/to/stage1 --output_dir runs/stage2
```

`base_model` is the RS-adapted Stage-1 backbone (a Qwen3-VL-8B checkpoint, local directory or
Hub id); it stays frozen. The recipe follows the paper: rank 64, `α_lora` 32, AdamW at 1e-4 for
both the adapters and SSE-U, cosine schedule with 5% warm-up, weight decay 1e-3, gradient clipping
5.0, one epoch, images of 3,136 to 12,845,056 pixels, 16,384 tokens. The effective batch is
`per_device_train_batch_size × gradient_accumulation_steps × num_gpus` and is 256 in the paper
(1 × 16 × 16 GPUs); the config ships `1 × 64` for 4 GPUs, which gives 5,820 optimizer steps.

<details>
<summary><b>Things worth knowing, speed-ups, and the one option beyond the paper</b></summary>

<p align="center"><a href="assets/figures/fig_optimization.pdf"><img src="assets/figures/fig_optimization.svg" alt="Stage-2 learning-rate schedule, gradient norm and GSD loss weight" width="85%"></a></p>

Things worth knowing:

- **Every sample is drawn.** One epoch of the `BalancedScaleSampler` covers the whole corpus; a
  handful of exact-GSD samples are re-drawn only to fill the last window.
- **Checkpoints are small.** Only the adapters and SSE-U are written
  (`cshlora_adapters.safetensors`, `sse_u.safetensors`, `scaleearth_config.json`); the backbone is
  never re-saved. Re-running the same command resumes from the newest `checkpoint-*`.
- **Trainable parameters stay in float32** while the frozen backbone is bf16. At bf16 precision
  an update of 1e-4 on `τ = 1` or `τ = 4` rounds to zero, which would freeze the thresholds.
- **Weight decay does not pull `τ` or `α` towards zero.** `τ` is decayed towards its
  initialisation instead (`tau_anchor_decay`), `α` is not decayed. `gate_lr` sets a separate
  learning rate for both.
- Logged per step: `vlm_loss`, `gsd_nll`, `range_nll`, the SSE-U error and σ, the share of
  SSE-routed samples, the mean `τ` of each rank group, the mean `α`, and peak GPU memory.

Three changes cut wall-clock time without changing the gradients:

- **The LM head is applied only at supervised positions**, which gives the same loss as the
  standard causal-LM loss without building a `[16k, 152k]` logit matrix.
- **Gradient checkpointing only on long sequences** (`checkpoint_min_tokens: 2048`). About 95% of
  the corpus is far shorter and skips the recomputation in the backward pass.
- **Cost-aware ordering** (`cost_aware_order`). Within one optimizer step the samples are dealt so
  that all DDP ranks process similarly sized inputs at the same time. With random order on 4 GPUs,
  20% of the micro-steps wait for an 8k-pixel GeoLLaVA scene while the other ranks hold 120-pixel
  patches; with cost-aware order it is 6%, and the set of samples in each step is unchanged.

One option goes beyond the paper and is on in the shipped config:

- **Interval likelihood for range-annotated samples** (`range_nll_weight: 1.0`). In the paper only
  exact-GSD samples enter `L_nll`. Here a sample annotated with `[lo, hi]` also supervises SSE-U
  through `−log(Φ((hi−μ)/σ) − Φ((lo−μ)/σ))`, the probability the predicted Gaussian puts on the
  interval. Set it to `0` for the exact loss of the paper.

</details>

### Slurm

[`scripts/slurm/`](scripts/slurm) holds a single-node workflow. Edit `env.sh`, then from the
repository root:

```bash
bash   scripts/slurm/setup_env.sh           # conda env on fast project storage
sbatch scripts/slurm/download_assets.sh     # checkpoint, images, annotations, dataset config
sbatch scripts/slurm/smoke_test.sbatch      # 1 GPU: a few steps, resume, one inference
sbatch scripts/slurm/train_stage2.sbatch    # 4 GPUs, DDP, auto-resume, requeue-safe
```

The scripts request GPUs by model (`--gpus=pro6000:4`) and leave CPU and memory to the
scheduler; adjust the `#SBATCH` lines to your site. Run the smoke test before the multi-GPU job.
[`scripts/slurm/RUNBOOK.md`](scripts/slurm/RUNBOOK.md) is a step-by-step version with the checks
to pass at each stage, written so that it can be handed to a coding agent on the cluster.

## Inference

```bash
# no metadata: SSE-U estimates the scale, 1 m fallback when it is unsure
python -m scaleearth.infer --base_model /path/to/stage1 --adapter runs/stage2/adapter_final \
    --image scene.png --question "How many buildings are visible?"

# with sensor metadata
python -m scaleearth.infer ... --gsd 0.3

# GSD spoofing: answer the same question at g* × 10^δ
python -m scaleearth.infer ... --sweep=-1,-0.5,0,0.5,1
```

```python
from scaleearth.infer import load, answer

model, processor = load("/path/to/stage1", "runs/stage2/adapter_final")
out = answer(model, processor, ["scene.png"], "What can you see on both sides of the river?")
# {'answer': ..., 'gsd_used': 0.42, 'gsd_source': 'sse', 'sse_gsd': 0.42, 'sse_sigma': 0.11}
```

## Repository layout

```
scaleearth/
  models/cs_hlora.py     gated LoRA layer, injection into the LLM blocks
  models/sse_u.py        heteroscedastic scale head + Gaussian NLL
  models/scaleearth.py   backbone wrapper: ViT hooks, scale resolver, loss, generate, save/load
  data/                  GSD schema, dataset, collator, BalancedScaleSampler
  train.py               Stage-2 trainer (HF Trainer, single GPU or DDP)
  infer.py               scale-conditioned decoding and the GSD sweep
examples/demo.py         the demo above
docs/TUTORIAL.md         step-by-step tutorial
tools/                   dataset converters, image-size indexer and the data checker
configs/                 training recipe, dataset config, annotation checksums
scripts/slurm/           cluster workflow and RUNBOOK.md
tests/                   unit and end-to-end tests on a tiny random Qwen3-VL (CPU)
```

```bash
pip install pytest && pytest tests -q
```

## Status

Released: the official model, the GeoScale-VQA annotations, Stage-2 training and inference in bf16,
and the converters for the public sources. Not included yet: the Stage-1 full-parameter SFT script (it is a standard Qwen3-VL
fine-tune on RS-GPT4V; see App. C.1 of the paper for the recipe), the 4-bit QLoRA variant, the
generation pipeline of MtSCCD-VQA and PatternNet-VQA, and the analysis
scripts behind the paper's figures.

## Citation

```bibtex
@article{zhang2026scaleearth,
  title   = {One Adapter, Every Resolution: GSD-Conditioned Hierarchical Low-Rank Adaptation for Remote Sensing VLMs},
  author  = {Zhang, Song and Chen, Yanlong and Chen, Yining and Zhang, Xiaowei and Li, Yawei},
  journal = {arXiv preprint arXiv:2605.07562},
  year    = {2026}
}
```

## Contact

Questions and feedback: Yanlong Chen, [yanlong.chen@ntu.edu.sg](mailto:yanlong.chen@ntu.edu.sg), or open an
[issue](https://github.com/deep-efficiency-ntu/ScaleEarth/issues).

## Acknowledgements and licences

The code is released under the MIT licence. It builds on
[Qwen3-VL](https://github.com/QwenLM/Qwen3-VL) and 🤗 Transformers. The datasets keep their own
terms: the RSVQA datasets ([LR](https://zenodo.org/records/6344334),
[HR](https://zenodo.org/records/6344367), [xBEN](https://zenodo.org/records/5084904)) are
CC BY 4.0, and GeoLLaVA-8K, PatternNet, MtSCCD and their source imagery are for non-commercial
research use. Please cite the original datasets when you
use them.
