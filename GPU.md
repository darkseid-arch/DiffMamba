# GPU training and validation

Use a Python 3.10/3.11 environment and a matching NVIDIA driver, PyTorch and torchvision pair. A documented baseline installation is:

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements-gpu.txt
python gpu.py doctor
```

See [official version pairs](https://docs.pytorch.org/get-started/previous-versions/) and the [current installer](https://pytorch.org/get-started/locally/) for hardware requiring newer CUDA wheels. The example is not a promise of compatibility with every GPU. No runtime was tested locally.

`gpu_config.json` uses the full five-level ResNet101 hybrid model, batch 2, 256 crops, FP32 and zero data-loader workers. Memory use is unmeasured. Set manifest paths, class encoding, input bands and local pretrained weights before training. Never use a 6-class ISPRS checkpoint with a 15-class GID setup. See [README.md](README.md) for commands and [data setup](docs/DATASETS.md) for labels.

```bash
python gpu.py train --dry-run
python gpu.py train
python gpu.py train --precision fp16
python gpu.py train --resume artifacts/gpu/last.pt
python gpu.py validate --checkpoint artifacts/gpu/best.pt --manifest data/vaihingen/manifests/test.json
python gpu.py predict --checkpoint artifacts/gpu/best.pt --image /data/scene.tif
```

The launcher uses `cuda:0` by default and fails clearly if CUDA is unavailable; it does not silently switch to CPU. `--dry-run` prints commands without importing PyTorch or querying the GPU. FP16 uses gradient scaling; BF16 requires device support. Selective recurrence and loss reductions use FP32. For a target-machine runtime check:

```bash
python tools/check_runtime.py --device cuda:0 --backend torch
```

`backend=torch` is a trainable chunked selective recurrence on CUDA tensors. It needs no extension but may be slower/more memory intensive than a compiled scan. Optional acceleration on a supported Linux/CUDA toolchain:

```bash
python -m pip install -r requirements-cuda-scan.txt --no-build-isolation
python run.py train --config gpu_config.json --device cuda:0 --backend cuda
python tools/check_runtime.py --device cuda:0 --backend cuda
```

The optional upstream `mamba-ssm` extension must match your CUDA/compiler/PyTorch build. It is never installed or selected automatically. Do not assume Windows extension availability. See [upstream requirements](https://github.com/state-spaces/mamba). Backend changes preserve the model parameter layout but can change numerical results; validate them on the target machine.

For out-of-memory failures, lower batch size first, then crop/tile size (minimum 32), then the explicit attention grids. Changing widths selects a different architecture and is not automatic. The default fixed BatchNorm statistics support small batches; document any change. Changing crops/grids/training repeats changes the experiment. CPU accumulators for very large original scenes can also consume substantial host RAM. No speed or memory claim is made.
