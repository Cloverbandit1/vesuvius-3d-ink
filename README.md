# Vesuvius Native 3D Ink Detection

> **WORK IN PROGRESS.** This repository is being prepared for the Vesuvius Challenge December Progress Prize (due Fri Jan 1, 2027, 2:59 AM ET) and the 3D Ink Detection Prize (due Mon Jan 11, 2027, 2:59 AM ET). Code, results and documentation may change. Nothing here is a final submission.

## Overview
This repository contains our native 3D ink-detection code, held-out validation split, training-region inventory, verified evaluation results, and checkpoint manifest.

- **Architecture (`src/model_ink9.py`)**: 3D STOS 25.57M encoder (`stos-25.57m-linear-fs4.pt`) fused with a frozen DINOVOL v2 ViT-B/8 Paris-4 teacher backbone (`dinovol_v2_ps8_paris4_step352500_teacher_backbone.pt`), multi-scale adapters on transformer blocks `[5, 11, 17]`, rank-8 LoRA on blocks `[18..23]`, and EMA weights.
- **Ensemble (`src/eval_predblend.py`)**: Prediction-level probability averaging across 3 independently trained checkpoints (`run13_best.pt` step 3000, `run17_best.pt` step 3000, `run19_best.pt` step 4000), evaluated plain (1x) and with 4x test-time augmentation (TTA4).
- **Input crop**: 128 x 128 x 128 voxels at 7.91–9.362 um (about 1.0–1.2 mm per side, well within the 2.5 mm / 256^3 3D Ink Prize limit). No mesh or segmentation is used at inference time.

## Verified Held-Out Results (528 Deduplicated Cubes)
Evaluated on 528 held-out cubes from 2 held-out segments on `PHerc0139` (112 cubes) and `PHerc1667` (416 cubes), after removing 79 raw validation cubes whose CT coordinates overlapped training cubes (`607 -> 528`). Source: `results/eval3d_predblend_r13_r17_r19_summary.json`.

| Model / Ensemble | Mode | All Ink AUROC | All Ink AP | All Best Dice | Surface AUROC | PHerc0139 AUROC | PHerc1667 AUROC |
|---|---|---:|---:|---:|---:|---:|---:|
| `run13_best` (step 3000) | plain | 0.6496 | 0.4113 | 0.4516 | 0.6377 | 0.6129 | 0.6522 |
| `run13_best` (step 3000) | TTA4 | 0.6609 | 0.4204 | 0.4608 | 0.6391 | 0.6249 | 0.6628 |
| `run17_best` (step 3000) | TTA4 | 0.6591 | 0.4268 | — | — | 0.6224 | 0.6662 |
| `run19_best` (step 4000) | TTA4 | 0.6477 | 0.4023 | — | — | 0.6272 | 0.6482 |
| **3-Model Pred Blend (r13+r17+r19)** | **plain** | **0.6607** | **0.4229** | **0.4589** | **0.6407** | **0.6286** | **0.6620** |
| **3-Model Pred Blend (r13+r17+r19)** | **TTA4** | **0.6665** | **0.4281** | **0.4651** | **0.6423** | **0.6321** | **0.6690** |

## Training Data & Reserved-Region Compliance
- Full table of every training and validation volume, segment ID, voxel size, and `(Z, Y, X)` coordinate range: `data/training_regions.md` and `data/training_regions.csv`.
- Exact 528 deduplicated held-out validation cube list: `data/val_split.csv`.
- Raw cube manifest with per-cube SHA-256 hashes: `data/manifest.json`.
- Reserved-region audit (`src/reserved_guard.py`, `data/gp_volumes.tsv`): **0 violations** across all 13 reserved 2027 Grand Prize scrolls (`PHerc0125`, `PHerc0191`, `PHerc0211`, `PHerc0257`, `PHerc0268`, `PHerc0358`, `PHerc0800`, `PHerc0813`, `PHerc0826`, `PHerc1203`, `PHerc1218`, `PHerc1447`, `PHerc1545`).

## Status: what is verified and what is not

**Verified**
- Held-out evaluation on 528 deduplicated cubes: the 3-model prediction blend of `run13_best`, `run17_best` and `run19_best` reaches **0.6665 ink AUROC with 4x test-time augmentation** (0.6607 plain). Details: `results/eval3d_predblend_r13_r17_r19_summary.json`.
- Reserved-region audit: 0 violations across the 13 reserved Grand Prize scrolls.
- Whole-volume / z-range inference pipeline (`src/infer_volume_ink9.py`): tested on CPU with a stand-in (mock) predictor only. The blended sliding-window output matched an independent brute-force reference exactly, and z-range outputs matched the same region of the whole-volume output.

**Not yet verified**
- The whole-volume inference script has **not** yet been run with the real trained checkpoints.
- The inference-only weight export (`src/export_inference_weights.py`) has not yet been run on the real checkpoints.
- There is **no comparison against public baseline methods** on the same 528 cubes yet.
- `run20` is still training and has not been evaluated.

## Weights
Model weights are **not** included in this repository yet. They will be added as a GitHub release once the inference-only exports are made and checked. File names, sizes and SHA-256 hashes are listed in `weights/README.md` and `weights/WEIGHTS_MANIFEST.json`.

The two public base models can be downloaded from Hugging Face:
- stos 25.57M: https://huggingface.co/scrollprize/stos (place at `data/models/stos-25.57m-linear-fs4.pt`)
- DINOVOL v2 ps8 paris4 teacher backbone: https://huggingface.co/scrollprize/dinovol_v2_ps8_with_paris4_352500 (place at `data/models/dinovol_v2_ps8_paris4_step352500_teacher_backbone.pt`)

## Setup
1. Install Python dependencies (versions not pinned yet):
   ```bash
   pip install torch numpy zarr tifffile timm einops huggingface_hub scipy pillow
   ```
2. Fetch the upstream ScrollPrize villa source (MIT), which `src/model_ink9.py` imports. The script clones https://github.com/ScrollPrize/villa into `repos/villa` and checks out commit `61a1a0bdab1d43d57ea4982777254d52e16b697d`, which matches our copy byte for byte:
   ```bash
   bash scripts/setup_villa.sh
   ```
   If the script cannot be used, clone villa into `repos/villa` yourself.

## Repository Contents
- `src/`: `model_ink9.py`, `train_ink9.py`, `eval_3d_val.py`, `eval_predblend.py`, `build_dataset_9um.py`, `reserved_guard.py`, `blend_ckpts.py`, `make_preview.py`, `solving_feed.py`, `infer_volume_ink9.py` (whole-volume / z-range inference), `export_inference_weights.py` (inference-only weight export)
- `INFERENCE.md`: reviewer run instructions (draft)
- `LICENSES.md`, `licenses/`, `third_party/villa-LICENSE`: third-party license record and license copies
- `scripts/setup_villa.sh`: fetches the pinned upstream villa source
- `data/`: `manifest.json` (cube coordinates and per-cube SHA-256 hashes), `gp_volumes.tsv`, `training_regions.csv`, `training_regions.md`, `val_split.csv`
- `results/`: `eval3d_predblend_r13_r17_r19_summary.json`. The preview image of held-out ink maps is not included here yet.
- `weights/`: `WEIGHTS_MANIFEST.json`, `README.md`, `DINOVOL_LICENSE_MIT.txt`

## Reproducing Evaluation (on a GPU machine with data and weights)
```bash
python src/eval_predblend.py \
  --checkpoints checkpoints/run13_best.pt checkpoints/run17_best.pt checkpoints/run19_best.pt \
  --data-dir data/train9um \
  --out-dir outputs/eval3d_predblend_r13_r17_r19
```

## Whole-volume / z-range inference (`src/infer_volume_ink9.py`)
The 3D Ink Detection Prize asks for "a script that runs inference on a whole volume or on a z-range of one (z-ROI)"; inference takes a single 3D crop of at most 2.5 mm per side, with no segmentation or outside information, except simple blending of overlapping crops. The script writes the upstream ScrollPrize convention (stos/infer.py): OME-Zarr, uint8 = round(probability x 255), level 0, axes z, y, x, same grid as the input. A multi-page uint8 TIFF stack is also available (`--out x.tif`). See `INFERENCE.md` for details.

```bash
python src/infer_volume_ink9.py --volume <volume.zarr or URL> --voxel-um 9.362 \
  --ckpts checkpoints/run13_best.pt checkpoints/run17_best.pt checkpoints/run19_best.pt \
  --tta 4 --out outputs/<scroll>_ink.zarr            # whole volume
  # add --z-range Z0 Z1 for a z-ROI (half-open, level-0 voxels)
```

## License
Our own code and weights are released under the MIT License; see `LICENSE`. Third-party components (villa source, stos and DINOVOL base models) are MIT; see `LICENSES.md`. The license of the training data has not been recorded yet; this repository contains only cube coordinates and hashes, not derived data cubes.
