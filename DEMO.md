# Demo

## Real aerial imagery

Open `demo.html` directly after downloading. Two real Vaihingen examples and their published color reference panels are embedded as PNG data URLs. They come from Figure 8 of the supplied paper, not an AI image generator. Input bands retain the false-color display printed in the figure. The sample selector, overlay opacity and side-by-side PNG export work without a server or GPU.

The model-output panel is empty initially. Use its file input to display a color-mask output exported by `run.py predict`; it must have the same dimensions as the selected input. A user-loaded input clears the reference/model-output state. Printed references and loaded color masks are viewed qualitatively; this viewer does not calculate IoU from compressed publication colors or run a neural network. For original-data quantitative evaluation, use `run.py evaluate`.

Image attribution, extraction coordinates, license and limits are in [assets/real_imagery/README.md](assets/real_imagery/README.md). Article panels use CC BY-NC 4.0; preserve attribution and the non-commercial restriction.

## Optional compact-model exercise

On your training machine:

```bash
python demo.py --device cuda:0 --epochs 5 --output artifacts/demo
```

This separate command trains a five-stage compact-encoder DiffMamba variant (all four proposed modules remain active) on eight procedural training scenes (seeds 21-28), selects a checkpoint on validation scenes 801-802, and exports its real prediction on held-out procedural scene 901 to `artifacts/demo/DiffMamba_Demo.html`. A second test scene 902 remains available. Compact widths are 8/16/24/32/48, two views/heads, 4x4 attention grids and state dimension 4. It is an execution exercise, not the ResNet101 benchmark model or a paper-data training result. This script was not run during preparation. The initial real-imagery viewer and this optional procedural model exercise are labeled separately.
