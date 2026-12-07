# ScaleEarth tutorial

From a fresh machine to answers about your own images, then to training on your own data.
Every output below was produced by the official model on the images in [`assets/demo`](../assets/demo).

1. [Install](#1-install)
2. [Download the model](#2-download-the-model)
3. [Ask a question](#3-ask-a-question)
4. [Give the GSD when you know it](#4-give-the-gsd-when-you-know-it)
5. [Python API](#5-python-api)
6. [GSD sweep](#6-gsd-sweep)
7. [Run the demo](#7-run-the-demo)
8. [Train on your own data](#8-train-on-your-own-data)

## 1. Install

```bash
git clone https://github.com/deep-efficiency-ntu/ScaleEarth.git && cd ScaleEarth
conda create -n scaleearth python=3.11 && conda activate scaleearth
pip install torch torchvision            # pick the wheel that matches your CUDA
pip install -r requirements.txt && pip install -e . --no-deps
```

## 2. Download the model

```bash
hf download ForeverBlue/ScaleEarth --local-dir ckpt
```

`ckpt/` holds the backbone and `ckpt/adapter/` the CS-HLoRA weights, the SSE-U head and the vision tower.

## 3. Ask a question

<img src="../assets/demo/residential_0.15m.png" width="300">

```bash
python -m scaleearth.infer --base_model ckpt --adapter ckpt/adapter \
    --image assets/demo/residential_0.15m.png \
    --question "How many residential buildings are visible?
Answer the question using a single word or phrase."
```

```json
{
  "answer": "13",
  "gsd_used": 0.2093677818775177,
  "gsd_source": "sse",
  "sse_gsd": 0.2093677818775177,
  "sse_sigma": 0.014937972649931908
}
```

No GSD was given, so SSE-U estimated it from the image: `gsd_source` is `sse`, `sse_gsd` is the estimate in metres and
`sse_sigma` its uncertainty in log10 units. When `sse_sigma` exceeds 0.3 the model falls back to 1 m and reports
`gsd_source: fallback`.

## 4. Give the GSD when you know it

```bash
python -m scaleearth.infer --base_model ckpt --adapter ckpt/adapter --gsd 0.15 \
    --image assets/demo/residential_0.15m.png --question "..."
```

```json
{
  "answer": "13",
  "gsd_used": 0.14999999105930328,
  "gsd_source": "metadata",
  "sse_gsd": 0.2093677818775177,
  "sse_sigma": 0.014937972649931908
}
```

The same call on a Sentinel-2 tile at 10 m:

<img src="../assets/demo/coast_10m.png" width="220">

```bash
python -m scaleearth.infer --base_model ckpt --adapter ckpt/adapter --gsd 10 \
    --image assets/demo/coast_10m.png --question "Is there a water area?
Answer the question using a single word or phrase."
```

```json
{
  "answer": "yes",
  "gsd_used": 10.0,
  "gsd_source": "metadata",
  "sse_gsd": 10.945859909057617,
  "sse_sigma": 0.3307436406612396
}
```

## 5. Python API

```python
from scaleearth.infer import load, answer

model, processor = load("ckpt", "ckpt/adapter")

out = answer(model, processor, ["assets/demo/residential_0.15m.png"],
             "Describe this image in one sentence.")            # SSE-U estimates the scale
out = answer(model, processor, ["assets/demo/residential_0.15m.png"],
             "Describe this image in one sentence.", gsd=0.15)  # GSD from the sensor metadata
print(out["answer"], out["gsd_used"], out["gsd_source"])
```

`answer` takes a list of image paths, so change-detection questions pass two images.

## 6. GSD sweep

`--sweep` answers the same question at `g* × 10^δ` for each offset `δ`, where `g*` is the scale the model would use on its
own. It shows how the answer depends on the scale fed to the gates:

```bash
python -m scaleearth.infer --base_model ckpt --adapter ckpt/adapter \
    --image assets/demo/residential_0.15m.png --sweep=-1,-0.5,0,0.5,1 \
    --question "How many residential buildings are visible?
Answer the question using a single word or phrase."
```

```
{
  "reference": {
    "answer": "13",
    "gsd_used": 0.2093677818775177,
    "gsd_source": "sse",
    "sse_gsd": 0.2093677818775177,
    "sse_sigma": 0.014937972649931908
  },
  "sweep": [
    {
      "delta": -1.0,
      "gsd": 0.02093677781522274,
      "answer": "14"
    },
    {
      "delta": -0.5,
      "gsd": 0.06620790809392929,
      "answer": "13"
    },
    {
      "delta": 0.0,
      "gsd": 0.2093677520751953,
      "answer": "13"
    },
    {
      "delta": 0.5,
      "gsd": 0.6620790362358093,
      "answer": "14"
    },
    {
      "delta": 1.0,
      "gsd": 2.0936777591705322,
      "answer": "14"
    }
  ]
}
```

## 7. Run the demo

```bash
python examples/demo.py --base_model ckpt --adapter ckpt/adapter
```

It asks every question of the README demo twice, without metadata and with the sensor GSD, and writes `demo_results.json`.

## 8. Train on your own data

Write your samples as LLaVA-style conversations with a `gsd` field in metres per pixel: a number when it is known
exactly, a `[lo, hi]` pair for a range, `-1` when it is unknown.

```json
[{"image": "my_scene/0001.png",
  "conversations": [{"from": "human", "value": "<image>\nHow many ships are in the harbour?"},
                    {"from": "gpt", "value": "7"}],
  "source": "my_data",
  "gsd": 0.5}]
```

List the file in a dataset config, next to the GeoScale-VQA sources if you want them
([`configs/datasets_geoscale.json`](../configs/datasets_geoscale.json)):

```json
[{"annotation_path": "data/annotations/my_data.json", "data_path": "/path/to/images", "source": "my_data", "default_gsd": -1}]
```

Check it, then train:

```bash
python tools/check_data.py my_datasets.json --check-images --open 100

python -m scaleearth.train --config configs/stage2_geoscale.yaml \
    --base_model ckpt --dataset_config my_datasets.json --output_dir runs/my_run
# several GPUs on one node
torchrun --nproc_per_node 4 -m scaleearth.train --config configs/stage2_geoscale.yaml \
    --base_model ckpt --dataset_config my_datasets.json --output_dir runs/my_run
```

The run writes `runs/my_run/adapter_final/`; use it as `--adapter` in the commands above. The GeoScale-VQA annotations are on
[Hugging Face](https://huggingface.co/datasets/ForeverBlue/GeoScale-VQA); the README lists where the images come from.
