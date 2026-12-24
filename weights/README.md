# Model Weights Manifest

**Status:** Weights are not in this repository yet. They will be added as a GitHub release once the inference-only exports are made and checked.

## Ensemble Checkpoints (Best Held-Out Blend: 0.6665 Ink AUROC, 4x TTA)

| File | Expected repo path | Size (bytes) | Step | SHA-256 |
|---|---|---:|---:|---|
| `run13_best.pt` | `checkpoints/run13_best.pt` | 313,766,589 | 3000 | `4bc03977488e503b55a129d50d1b1858de111ff6d8a991e4f4caf5dc5de17f7d` |
| `run17_best.pt` | `checkpoints/run17_best.pt` | 316,774,861 | 3000 | `e95e423aee4e81d13a705183e6e250e542947dae5f58c053c35923ad158d96e2` |
| `run19_best.pt` | `checkpoints/run19_best.pt` | 313,766,653 | 4000 | `ca03a747ab303047e5f49fca845a4fb02bf9de1272139e96c7e8e0b59484626e` |

## Required Public Base Pretrained Weights

| File | Source | License | Size (bytes) | SHA-256 |
|---|---|---|---:|---|
| `stos-25.57m-linear-fs4.pt` | ScrollPrize STOS 25.57M encoder | Check upstream model card | 102,396,684 | `6f6e11ce85b8f0fa744e4d1630354747669bd83b2e9136248b095184558f94ba` |
| `dinovol_v2_ps8_paris4_step352500_teacher_backbone.pt` | `scrollprize/dinovol_v2_ps8_with_paris4_352500` | MIT | 863,606,099 | `e041ca870dd2570f8a44d1dd26db1197b3f74121f62023bc774fbc9d40e51a59` |

## Export Step Before Any Public Release
- Each `run*_best.pt` (~314 MB) currently holds three weight copies (`model`, `raw_model`, `ema_model`) and no optimizer state.
- Before release, export inference-only weights (~104 MB each) with `src/export_inference_weights.py` so the release files are compact and clean. Note: the export keeps the stored `model` weights, which is what the held-out evaluation used (raw weights for run13 and run17, EMA weights for run19).
