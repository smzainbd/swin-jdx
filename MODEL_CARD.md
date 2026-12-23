# Model Card: SwinJDX

*Quantitative figures are derived from 5-seed (`42, 1337, 2025, 7, 99`) evaluation outputs and CMPB/v13 audit controls on the internal VinDr-CXR test split (`N=1,500`, `n=805` High-Support-8 boxes, `n=896` all-14 boxes) and external CheXlocalize test split (`n=725` instances).*

## Model Details

- **Developed by**: S M Zain and Mohammad Yazdi
- **Model type**: Multi-label thoracic radiograph classifier with a coupled stride-8 (`P3`, $`56\times 56`$) Log-Sum-Exp ($`r=5.0`$) occurrence head and a stride-32 (`P5`, $`14\times 14`$) global classification head fused via $`\hat{z}_c = 0.5\,z_c^{(P5)} + 0.5\,z_c^{(P3)}`$, trained with `BCEWithLogitsLoss(pos_weight <= 20.0)` and per-instance box-area-quantile Soft-Dice guidance against 2-of-3 connected-component radiologist union boxes (`swinjdx/data/box_consensus.py`).
- **Backbones**: `swin_tiny_patch4_window7_224` and `convnext_tiny.fb_in22k_ft_in1k_384` (`timm==1.0.9`), `img_size=448` (plus `640` ConvNeXt-Tiny resolution probe), `in_chans=1`.
- **Training schedule**: Fixed 25-epoch schedule (`early_stopping: false`), checkpoints storing configuration snapshot, random seed, and commit hash.
- **Code license**: MIT (`LICENSE`). Trained weights are derived from credentialed clinical datasets (VinDr-CXR and CheXpert/CheXlocalize); any weight redistribution is subject to the PhysioNet Credentialed Health Data License 1.5.0 and Stanford AIMI Research Use Agreement.

## Intended Use and Clinical Disclaimer

- **Intended use**: Academic research investigating whether intermediate bounding-box guidance improves post-hoc attribution localization and deletion-based faithfulness under zero-box-shot class hold-out, cross-image permutation controls, anatomy-matched deletion baselines, and cross-hospital distribution shift.
- **Out-of-scope / Not a medical device**: This model is **not** a diagnostic medical device, clinical decision-support system, or regulatory-cleared triage tool. It has not undergone prospective clinical trials or multi-reader clinical validation and must not be used to guide patient care.
- **Data-use guardrails**: Per-image evaluation CSVs store only de-identified image identifiers and model scores; ground-truth labels and masks are joined at runtime from private local dataset manifests.

## Training and Evaluation Data

- **VinDr-CXR v1.0.0** (Nguyen et al., *Scientific Data* 2022; PhysioNet `https://doi.org/10.13026/3akn-b287`): 15,000 3-reader radiographs split via iterative stratification (`seed=42`) into train ($`12,000`$), validation ($`1,500`$), and locked internal test ($`1,500`$; 8 powered / High-Support-8 classes with $`n_{\text{test, box}} \ge 27`$, 6 exploratory classes).
- **CheXlocalize / CheXpert** (Saporta et al., *Nature Machine Intelligence* 2022; Irvin et al., 2019; Stanford AIMI `https://doi.org/10.71718/hap9-kn94`): Evaluated zero-shot on 322 positive-mask frontal images (518 total frontal radiographs, $n=725$ lesion instances) in the CheXlocalize test set.

## Quantitative Summary

### Five-Seed Core Stability (`42, 1337, 2025, 7, 99`, VinDr-CXR Internal Test)

| Model Family | HS8 Macro-AUROC (mean ± SD) | HS8 Coupled IG `miou_area_matched` (mean ± SD) | HS8 $`\Delta\mathrm{rAOPC}_{\mathrm{unif}}`$ (mean ± SD) |
|---|---|---|---|
| CLS-only (`m2`) | `0.9506 ± 0.0014` | `0.1606 ± 0.0099` | `0.4591 ± 0.0691` |
| Dual-Scale Guided (`m3`) | `0.9544 ± 0.0006` | `0.2596 ± 0.0090` | `0.5912 ± 0.0441` |
| Single-Scale GAIN (`gain`) | `0.9577 ± 0.0013` | `0.5631` (`all-14` mean; native `P5-CAM`) | `1.1302 ± 0.1839` (native `P5-CAM`) |

*Note: For `m2` and `m3`, HS8 $`\Delta\mathrm{rAOPC}_{\mathrm{unif}}`$ uses 24-step Coupled Layer-IG; for `gain`, it uses native `P5-CAM`. On the 3-seed negative control (`m3_shuffled`, seeds `42, 1337, 2025`), shuffled-box supervision yields HS8 AUROC `0.9523 ± 0.0015`, Coupled IG `miou_area_matched` `0.2219 ± 0.0006`, and $`\Delta\mathrm{rAOPC}_{\mathrm{unif}}`$ `0.5254 ± 0.0852`.*

### Same-Readout Permutation & Thoracic-Proxy Deletion Controls (`seed=42`, $`56\times 56`$ `P5-CAM`)

| Run | $`\mathrm{IoU}_{\mathrm{match}}`$ (HS8, $`n=805`$) | $`\mathrm{IoU}_{\mathrm{perm}}`$ | $`G_{\mathrm{inst}}`$ | Pixel-AP | $`\Delta\mathrm{rAOPC}_{\mathrm{unif}}`$ ($`n=250`$) | $`\Delta\mathrm{rAOPC}_{\mathrm{proxy}}`$ ($`n=250`$) |
|---|---|---|---|---|---|---|
| `m2_s42` (CLS-only) | `0.0937` | `0.0624` | `+0.0312` | `0.1740` | `0.3500` | `0.2339` |
| `m3_shuffled_s42` | `0.3639` | `0.3200` | `+0.0439` | `0.5298` | `0.7227` | `0.1914` |
| `m3_s42` (Dual-Scale) | `0.6073` | `0.2501` | `+0.3572` | `0.7879` | `0.5801` | `0.2364` |
| `gain_s42` | `0.5913` | `0.2489` | `+0.3424` | `0.7755` | `1.0319` | `0.5057` |

### Three-Seed Confirmatory Reference (`42, 1337, 2025`)

| Evaluation Endpoint | Guided vs. CLS-Only (Swin-Tiny) | Per-Seed Deltas (42, 1337, 2025) | Dataset Split |
|---|---|---|---|
| In-distribution `miou_area_matched` (Coupled IG) | `+0.0914` (`0.1766 -> 0.2680`, $p = 0.0001$) | `+0.1035, +0.0839, +0.0868` | VinDr internal test ($n=896$ boxes) |
| Powered 8-class Macro-AUROC ($`\delta_{\mathrm{NI}} = -0.02`$) | `+0.00368` (`0.9506 -> 0.9543`, 95% CI `[0.00114, 0.00661]`) | CLS-only: `0.9491, 0.9525, 0.9502`; Guided: `0.9540, 0.9552, 0.9537` | VinDr internal test ($`N=1,500`$) |
| Zero-box-shot `Cardiomegaly` transfer (`miou_area_matched`) | `+0.0177` (`0.1623 -> 0.1800`, $`p = 0.0001`$) | `+0.0244, +0.0163, +0.0123` | VinDr internal test ($`n=190`$ instances) |
| External `CheXlocalize test` (Coupled IG, pixel masks) | `+0.0250` (`0.1389 -> 0.1639`, $`p = 0.0001`$) | `+0.0279, +0.0388, +0.0084` | CheXlocalize test ($`n=725`$ instances) |
| Excess deletion sensitivity ($`\Delta\mathrm{rAOPC}_{\mathrm{excess}}`$) | `+0.1590` (`0.4074 -> 0.5663`, 95% CI `[0.1024, 0.2222]`) | `+0.0433, +0.1647, +0.2689` | VinDr internal test ($`n=896`$ boxes) |

## Limitations

- **Spatial resolution floor**: At $448\times 448$ input resolution, `P3` has a $56\times 56$ grid ($8\times 8$ px per token), limiting localization precision on very small lesions (`<2%` image area).
- **Random-deletion baseline sensitivity**: Uniform random deletion can yield negative $`\mathrm{rAOPC}_{\mathrm{unif}}`$, pushing excess $`\Delta\mathrm{rAOPC}_{\mathrm{unif}}`$ above `1.0`; reporting attribution and random curves separately alongside thoracic-proxy-first deletion ($`\Delta\mathrm{rAOPC}_{\mathrm{proxy}}`$) is required.
- **Calibration**: Training with `pos_weight > 1` introduces positive probability shift; post-hoc Platt logistic recalibration is required before any thresholded clinical evaluation.
- **Rare-class sample sizes**: Six rarer VinDr-CXR classes have fewer than 30 consensus-box test instances on the internal test split and are treated as exploratory.
