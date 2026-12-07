# DiffMamba

PyTorch code accompanying **DiffMamba: semantic diffusion guided feature modeling network for semantic segmentation of remote sensing images**.

Zhen Wang, Nan Xu, Zhuhong You and Shanwen Zhang. *GIScience & Remote Sensing*, 62(1), 2484829, 2025. [Paper DOI](https://doi.org/10.1080/15481603.2025.2484829).

The model combines a ResNet101 local encoder, efficient phase sensing (EPSM), a multi-view Transformer encoder (MVTrans), semantic diffusion alignment (SDAM) and a coordinate state space decoder (CAMamba). Training, full-image validation, overlapping tiled inference and checkpoint resume are provided. Code and documentation are English.

This source package was prepared from the supplied article. Unspecified details and contradictory settings are documented in [implementation notes](docs/IMPLEMENTATION.md). It does not claim equivalence to an unavailable historical source archive or reproduction of the reported scores. No model or GPU computation was run during preparation.

## Real imagery demo

Download and open [demo.html](demo.html). It immediately displays two real Vaihingen examples and their published reference panels extracted from Figure 8. These are false-color aerial images as printed in the article. The viewer works offline, accepts a user image and a model color-mask output, and can export a side-by-side preview. Published reference panels are qualitative; no metric or newly generated prediction is shown. [Demo instructions](DEMO.md) and [image attribution](assets/real_imagery/README.md).

## Install

Use Python 3.10 or 3.11. Install a matching CUDA PyTorch/torchvision pair on the training machine first. An example baseline for suitable NVIDIA drivers and GPUs is:

```bash
python -m venv .venv
# Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements-gpu.txt
```

For newer GPUs choose a compatible current wheel pair from the [official installer](https://pytorch.org/get-started/locally/). The default `backend=torch` selective recurrence operates on CUDA tensors without a compiled Mamba extension. Optional `backend=cuda` uses upstream `mamba-ssm`; see [GPU.md](GPU.md). Neither installation nor GPU memory use was tested here.

## Prepare your data

Obtain original imagery and labels from their maintainers under their own terms. No training dataset is bundled. Split original scenes before making patches. Manifests are nonempty JSON lists with image, mask and original-scene group:

```json
[{"image":"../images/scene01.tif","mask":"../labels/scene01.tif","group":"scene01"}]
```

Paths resolve relative to the manifest. For already cropped data, preserve the original scene ID with `--group-regex`. Duplicate groups, images or masks across training/validation/test are rejected.

```bash
python prepare_data.py manifest --images /data/images --masks /data/labels --image-glob "**/*.tif" --mask-extension .tif --output data/vaihingen/all.json
python prepare_data.py split --manifest data/vaihingen/all.json --output data/vaihingen/manifests --seed 42
# Optional exact counts, only when these source groups are actually available:
# python prepare_data.py split --manifest data/vaihingen/all.json --counts 23 7 3 --output data/vaihingen/manifests
python prepare_data.py tile --manifest data/vaihingen/manifests/train.json --size 2048 --stride 2048 --output data/vaihingen/train_tiles
```

Point `data.train` at `train_tiles/manifest.json` if exporting sub-images. Validation/test should retain original scenes for tiled original-size evaluation. Dataset layout, class colors/IDs, band selection and conflicting published split counts are in [DATASETS.md](docs/DATASETS.md).

## Train on GPU

Edit the selected JSON configuration to point at your manifests. Defaults initialize randomly and never download weights. To use the paper's ImageNet initialization, download a trusted Torchvision ResNet101 state dictionary yourself and set `training.pretrained` to that local path. The loader requires the entire compatible backbone state and records the loaded keys.

```bash
python gpu.py doctor
python gpu.py train --dry-run
python gpu.py train
python run.py train --config configs/vaihingen.json --device cuda:0
python run.py train --config configs/potsdam.json --device cuda:0
python run.py train --config configs/gid15.json --device cuda:0
```

The dataset profiles use SGD (lr=0.001, momentum=0.9, weight decay=0.001), polynomial decay and 1000 epochs with batch 8, following the stated training settings. `gpu_config.json` keeps the same model and changes batch to 2/workers to 0 as an unmeasured starting point. All use 256x256 crops. Token budgets, normalization and unspecified loss settings are explicit choices.

```bash
python gpu.py train --precision fp16
python gpu.py train --resume artifacts/gpu/last.pt
```

Resume restores both learning state and randomness at an epoch boundary: model, SGD optimizer, scheduler, AMP scaler, epoch, best validation mIoU, Python/NumPy/PyTorch/CUDA RNG and DataLoader shuffle generator. Resume uses the original schedule, data settings and manifest entries; initial pretrained weights are not reloaded. Bitwise reproducibility across different hardware/software or scan backends is not guaranteed. `best.pt` is chosen only on validation mIoU; the test split is never used for selection.

## Validate and predict

```bash
python gpu.py validate --checkpoint artifacts/gpu/best.pt --manifest data/vaihingen/manifests/test.json --output artifacts/test_metrics.json
python gpu.py predict --checkpoint artifacts/gpu/best.pt --image /data/scene.tif --output artifacts/prediction
```

Tiles enter the GPU one at a time, with CPU probability accumulation and Hann overlap weights. Outputs include `probabilities.npy` (C,H,W), `labels.png`, `color.png`, `overlay.png` and metadata; GID-15 additionally exports `raw_ids.png` (1..15). Metrics aggregate one confusion matrix over all valid pixels and report mIoU, per-class IoU/F1, average F1 and OA. Absent classes are excluded only when both predicted and ground-truth support are zero. Printed figure references are never evaluated.

## Package layout

```text
diffmamba/      Model modules, data, losses, engine and inference
configs/        Vaihingen, Potsdam and GID-15 profiles
assets/         Two real-image/reference example pairs and attribution
docs/           Paper mapping, implementation choices and dataset setup
tools/          Static source checks and target-machine runtime checks
run.py          train / evaluate / predict
gpu.py          doctor / train / validate / predict
demo.html       Standalone real-imagery viewer
demo.py         Optional compact-model exercise on procedural data
```

## Validation and licensing

Source parsing, imports, configs, documentation links, embedded image integrity and JavaScript syntax are checked without model execution. Both real-image selections and the reset control were also verified in a browser; the prediction panel stayed empty and the browser reported no script errors. Target-machine numerical checks are provided in `tools/check_runtime.py`; see [VALIDATION.md](VALIDATION.md). No pretrained weights, measured accuracy, latency or parameter/FLOP figures are claimed.

Code: [MIT](LICENSE). The article-derived example images: **CC BY-NC 4.0**, attributed separately in [THIRD_PARTY.md](THIRD_PARTY.md). The code license does not remove their non-commercial restriction or replace dataset terms.
