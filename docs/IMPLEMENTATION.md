# Paper mapping and explicit implementation decisions

This is a source package constructed from the article, not a verified recovery of its historical code. The following choices are material when interpreting a run.

| Article location | Code | Interpretation |
| --- | --- | --- |
| Figure 3, Section 3 | `diffmamba/model.py` | Independent ResNet101 and hierarchical MVTrans encoders; five aligned stages and four CAMamba decoder stages |
| Figure 4, Eqs. 1-7 | `diffmamba/epsm.py` | GAP + 1D channel convolution; learned pointwise amplitude/phase; cosine/sine mixing and gated sum |
| Figure 5, Eqs. 8-11 | `diffmamba/mvtrans.py` | View-specific position embeddings, adjacent-view cross-attention, global self-attention and feed-forward residuals |
| Figure 6, Eqs. 12-15 | `diffmamba/sdam.py` | Bidirectional query/key semantic alignment, 3x3 similarity-weighted feature differences and adaptive fusion |
| Figure 7, Eqs. 16-19 | `diffmamba/camamba.py` | Coordinate attention; DWConv + 1D selective SSM branch; four-direction 2D SSM branch; Hadamard fusion + residual |
| Eq. 22, Section 3.5 | `diffmamba/losses.py` | 0.25 * multiclass OHEM CE + 0.75 * supervised binary semantic-boundary BCE |
| Section 4.2 | `diffmamba/engine.py` | SGD, momentum 0.9, lr 0.001, weight decay 0.001, 1000 epochs, polynomial schedule |

## Encoder conflicts

Section 3 says ResNet101, while Figure 3 labels residual block counts 3/4/4/4. Canonical ResNet101 uses 3/4/23/3. This package follows the explicit ResNet101 name and loads compatible Torchvision weights locally. It uses the canonical 7x7 stem and five strides 2/4/8/16/32, matching the spatial pyramid in Figure 3. Section 4.2's output stride 12 conflicts with those spatial sizes and is not a standard ResNet dilation setting. No undocumented stride-12 construction is claimed. The final 2048-channel ResNet output is projected to 1024, matching the listed feature widths. Earlier levels can also be projected through adapters if widths are changed.

No weights are downloaded by model construction. `training.pretrained` must point to a complete local ResNet101 state dict; the classification head is ignored. Otherwise the backbone is random. ImageNet channel means/stds are applied to the three selected input bands when `imagenet_normalize=true`; applying this transfer normalization to NIR/false-color bands is a choice, not proof of matching the paper's preprocessing. `freeze_bn=true` fixes running statistics for all BatchNorm layers but trains their affine parameters. This helps small-batch operation and is not a stated paper setting. Set false only after choosing a suitable batch/data regime.

## EPSM

The text calls the channel operator both a 1x1 convolution and a kernel-5 channel interaction. Figure 4 fixes k=5; this is implemented as ECA-style Conv1d across channels with sigmoid. `eca_kernel=0` enables the odd adaptive formula with gamma=2 and b=1; these constants are not supplied by the article. The phase branch uses pointwise linear maps for amplitude and phase, then learned real/imaginary mixing. Figure 4's final addition is implemented as P + sigmoid(ECA(GAP(X))) * P. No FFT or complex-valued convolution is asserted by the equations.

## MVTrans

The number/definition of views, heads, depth, feed-forward ratio, patch/position interpolation and class-token behavior are not fully specified. Defaults are four views (identity, transpose, horizontal reflection, vertical reflection), one layer at each of the four Transformer stages, eight heads and a 2x feed-forward expansion. T1 is a stride-2 convolution as drawn. Each view is mapped back before averaging. Dense segmentation does not consume a classification token, so none is inserted.

Attention is performed on adaptive grids with at most `token_grid` squared tokens per view (default 16x16), and the resulting global feature is interpolated and added to the unpooled stage features. This is a resource-bounded implementation decision, not an exact full-resolution Transformer. Increase the grid only after evaluating memory use. Grids and view choices can materially affect results.

## SDAM

The paper explicitly describes a similarity/convolution mechanism inspired by diffusion. It supplies no DDPM noise schedule or diffusion sampling loss; none is invented here. The low/global streams at each stage are projected to shared query/key embeddings. The dot-product similarity and its transpose are row-normalized separately, allowing both directions to transport value features. Similarity matrices are computed on at most `alignment_grid` squared tokens per stream (default 16x16), then interpolated.

Equation 12 does not specify S numerically. The code uses softmax-normalized cosine guidance similarity over valid 3x3 neighbors, learned scalar offset weights and neighbor-minus-center feature differences. Border neighbors outside the image are excluded. Diffusion is computed on the mean aligned feature under mean low/high guidance; its channel-softmax weights (scaled by channel count) gate both aligned residual streams. This makes the underspecified dimensions of Eqs. 13-14 executable and is a completion choice. Constant features have zero SDC response.

Figure 3's left-to-right alignment connection is implemented as projected preceding-stage A, resized into the next stage; the first stage uses the local/global pair alone. In the decoder, CAMamba runs from stage 5 to stage 2, upsampling and fusing each aligned skip. AF follows Figure 6's expanded 3x3/BN/ReLU -> 1x1/BN/ReLU -> 3x3/BN/ReLU stack; the short text lists fewer operations.

## CAMamba and selective scan

Both branches receive independent coordinate attention; the first uses linear/DWConv/SiLU and a raster selective recurrence. The second omits DWConv and averages four corner-oriented diagonal scan orders. The article names four corner-to-corner directions but does not define all per-pixel permutations; deterministic anti-diagonal traversal is the explicit choice here. Every order is a complete invertible pixel permutation. Parameters are shared among the four second-branch directions.

The recurrence is h[t] = exp(delta[t] * A) h[t-1] + delta[t] B[t] u[t], followed by C[t] readout. A is learned negative diagonal decay; delta is positive; B/C are input-dependent. Learned direct feedthrough is applied once after directional averaging. `backend=torch` evaluates the recurrence in FP32 with checkpointed affine-prefix chunks. `backend=cuda` calls upstream `mamba_ssm`'s selective scan with the same parameters, without silent fallback. The two backends may differ numerically. This is the specified selective recurrence implementation, not a claim of using an unmodified upstream full Mamba block.

## Objective and boundaries

Algorithm 1's loss expression differs from Eq. 22. The implementation follows Eq. 22 and its alpha=0.25 ablation. Eq. 20 displays a binary expression even though the model is multiclass; this package uses multiclass cross-entropy and OHEM. Minimum hard fraction=0.25 and probability threshold=0.7 are explicit configurable choices absent from the article.

The article calls BCE a boundary loss but does not define its output head or targets. This implementation adds a single-channel boundary head supervised by four-neighbor label transitions, marking both sides of a transition. Ignore pixels and adjacent pixels are excluded from boundary BCE. Segmentation CE ignores only ignore labels. All-void batches produce a differentiable zero loss. Boundary scores are auxiliary; prediction uses only multiclass logits. No Dice loss, diffusion-noise loss or unsupplied deep-supervision loss is added.

## Training and metrics

Poly power=0.9, seed=42, gradient clipping=1, brightness/contrast jitter strength=0.2 and overlap=64 are completion settings. One crop per manifest item is sampled repeatedly using `patches_per_scene`; use 2048 sub-image export first where following that preprocessing paragraph. Validation runs on original scenes. These settings do not recreate unknown crop coordinates or split identities. OA is computed as sum(diagonal(confusion))/sum(confusion), the conventional multiclass pixel accuracy, because the printed equation's denominator is ambiguous. No paper scores are copied into generated evaluation files.

Checkpoints are written after validation at epoch boundaries, not in the middle of a batch. Resume checks the original resolved manifest entries as well as the schedule/data settings and restores optimization/RNG state. Input file contents are not rehashed in every checkpoint; do not change source data during a resumed experiment. Different hardware, PyTorch versions, worker behavior or scan backends may still alter results. The optional initial pretrained path is ignored on resume because the full model checkpoint takes precedence.
