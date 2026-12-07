# Dataset setup

Download original data from its maintainers: [ISPRS 2D semantic labeling](https://www.isprs.org/resources/datasets/benchmarks/UrbanSemLab/Default.aspx), and [GID](https://captain-whu.github.io/GID/). No account login, license acceptance or training-data download is automated. Public test imagery does not imply public labels; use only scenes for which you have authorized labels.

## ISPRS label colors

`label_mode=isprs` decodes exact RGB labels into these zero-based IDs:

| ID | Class | RGB |
| --- | --- | --- |
| 0 | Impervious surface | 255,255,255 |
| 1 | Building | 0,0,255 |
| 2 | Low vegetation | 0,255,255 |
| 3 | Tree | 0,255,0 |
| 4 | Car | 255,255,0 |
| 5 | Clutter/background | 255,0,0 |

Class 0 is a real class. White 255 RGB is impervious, not ignore. Unknown RGB values are rejected instead of silently becoming background. For alternative index masks use `label_mode=indexed`, classes 0..5 and ignore 255. No erosion of boundaries is applied by default; if using an official eroded-label protocol, document that transformation separately.

Vaihingen imagery is often IRRG rather than true RGB. The article calls it RGB, while its example figures visibly contain false color. Potsdam can be RGB, IRRG or RGBIR; the article lists R/G/NIR. `channels=[0,1,2]` selects array positions, not spectral names. Verify the order in your actual file and change the selected positions accordingly. TIFF arrays must be HWC with at most 16 bands; transpose band-first files explicitly before training. Normalize 8-bit data by 255, or configure `image_scale` for your pixel range. Display overlays use the first three selected bands and may be false color.

## GID-15 labels

`label_mode=gid15` requires a preconverted single-channel mask with raw 0=void and 1..15 in this order: industrial land, urban residential, rural residential, traffic land, paddy field, irrigated land, dry cropland, garden plot, arbor woodland, shrub land, natural grassland, artificial grassland, river, lake, pond. Internally these become class IDs 0..14 and void 255. If your files use a different class order or zero-based labels, convert explicitly or use `indexed` with matching class names. Do not map raw 0 to a valid class in gid15 mode. GID color masks require a conversion based on the metadata accompanying your downloaded release; no guessed universal raw palette is supplied. `data.palette` in the config is for output visualization, not decoding raw RGB labels.

## Splits and crops

Group entries by original scene and split before tiling or sampling crops. `prepare_data.py split` uses a deterministic 70/20/10 group allocation with nonempty splits. Use supplied official/external manifests when benchmarking against other work. Optional exact counts are accepted only if they sum to your actual group count; no inaccessible scenes or labels are invented.

The article lists Vaihingen 23/7/3 and Potsdam 26/8/4 source images. Its GID table lists 105/30/5, which sums to 140 rather than the stated 150; 70/20/10 for 150 would be 105/30/15. This package uses 105/30/15 if all 150 labeled source groups are actually present. None of these counts identifies the historical split membership.

For Vaihingen/GID the preprocessing paragraph calls for 2048x2048 sub-images then 100 sampled 256x256 crops per sub-image. The tiling helper writes lossless HWC image/raw mask `.npy` pairs and retains the original group ID. Boundary tiles align to the image edge, and small source images are kept without padding until crop time. Set `data.train` to that tile manifest and `patches_per_scene=100`. Potsdam samples 1000 crops per original scene. These choices are costly; reduce repeats explicitly when developing and report the change. The helper does not overwrite tile outputs. Keep original validation/test scenes for final evaluation.

The printed Figure 8 examples shipped with the viewer are not raw dataset tiles or evaluation masks. They must not enter training or dataset metrics.
