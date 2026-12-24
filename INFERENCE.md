# Inference instructions for reviewers (DRAFT)

> **Status: work in progress.**
> Written Thu Dec 24, 2026 (ET). **The real model has not yet been run through `src/infer_volume_ink9.py`.**
> Only the sliding-window pipeline has been tested, on CPU, with a stand-in ("mock") predictor.
> Everything marked **UNVERIFIED** below must be checked on a GPU machine before release.

## What the script does
`src/infer_volume_ink9.py` predicts ink directly in a 3D CT volume, with no segmentation or mesh. It works on a whole volume or on a z-range (z-ROI) of one, as the 3D Ink Detection Prize asks.
- It slides 128 x 128 x 128 crops (about 1.0-1.2 mm per side at 7.9-9.4 um, inside the 2.5 mm prize limit) with stride 64 by default.
- Each crop is predicted by three checkpoints, and their per-voxel ink probabilities are averaged (prediction blend).
- Overlapping crops are blended with a 3D Hann weight, the same one used by the sliding-window mode of `src/eval_3d_val.py`.
- `--tta 4` adds 4x in-plane test-time augmentation (identity, 180 degree rotation, flip, flip + 180 degree rotation).
- It reads no labels, segments, meshes or umbilicus file.

## Files and checkpoints
Put these under the repository root:

| Path | What | Size (bytes) | SHA-256 |
|---|---|---:|---|
| `checkpoints/run13_best.pt` | ensemble member, step 3000 (stored "model" = raw weights) | 313,766,589 | `4bc03977488e503b55a129d50d1b1858de111ff6d8a991e4f4caf5dc5de17f7d` |
| `checkpoints/run17_best.pt` | ensemble member, step 3000 (stored "model" = raw weights) | 316,774,861 | `e95e423aee4e81d13a705183e6e250e542947dae5f58c053c35923ad158d96e2` |
| `checkpoints/run19_best.pt` | ensemble member, step 4000 (stored "model" = EMA weights) | 313,766,653 | `ca03a747ab303047e5f49fca845a4fb02bf9de1272139e96c7e8e0b59484626e` |
| `data/models/stos-25.57m-linear-fs4.pt` | base model: ScrollPrize stos 25.57M (MIT) | 102,396,684 | `6f6e11ce85b8f0fa744e4d1630354747669bd83b2e9136248b095184558f94ba` |
| `data/models/dinovol_v2_ps8_paris4_step352500_teacher_backbone.pt` | base model: ScrollPrize DINOVOL v2 ps8 paris4 teacher backbone (MIT) | 863,606,099 | `e041ca870dd2570f8a44d1dd26db1197b3f74121f62023bc774fbc9d40e51a59` |

- The three checkpoints are the defaults of `--ckpts`. The script loads the stored `"model"` weights, which is exactly what the held-out evaluation used.
- The DINOVOL path is read from each checkpoint's saved `args` (a Windows relative path). Use `--dinovol-ckpt` if the file is somewhere else. Use `--stos-ckpt` to point to the stos file if it is not at `data/models/`.
- Base model downloads: `https://huggingface.co/scrollprize/stos` and `https://huggingface.co/scrollprize/dinovol_v2_ps8_with_paris4_352500`.
- `src/export_inference_weights.py` can write smaller inference-only copies (see "Weight export" below). **UNVERIFIED:** it has not been run on the real checkpoints, and the inference script has not been tested with exported files.

## Dependencies
- Python 3.12. The training and evaluation environment we used had Python 3.12.10 with torch 2.11.0+cu128, numpy 2.5.5, zarr 3.4.2, tifffile 2026.12.12, timm 1.0.32, einops 0.8.2, huggingface_hub 2.8.0, scipy 1.18.1 and pillow 13.0.0.
- Also needed: the upstream ScrollPrize villa source at `repos/villa/vesuvius/src` (MIT), which `src/model_ink9.py` imports.
- An NVIDIA GPU with CUDA is expected. The DINOVOL branch in `model_ink9.py` is written for CUDA with bfloat16 autocast. The script has a `--device cpu` path for small tests only, and that path is **UNVERIFIED**.
- Example install (versions not pinned yet):
  ```bash
  pip install torch numpy zarr tifffile timm einops huggingface_hub scipy pillow
  ```

## Inputs
- `--volume`: a CT volume as an OME-Zarr / zarr directory or URL (the level is chosen with `--level`, default 0), a `.npy` file, a multi-page `.tif`, or a folder of `.tif` slices. Reading a remote URL is **UNVERIFIED**.
- `--voxel-um`: voxel size of the chosen level in micrometers, for example 9.362, 8.64 or 7.91. The script stops if 128 voxels would be more than 2.5 mm.
- Input conversion matches training: uint16 is converted with `>> 8`, and crops are fed as float32 / 255.
- Coordinates are level-0 voxel indices in (z, y, x) order. `--z-range Z0 Z1` is half-open, [Z0, Z1).

## Commands
Run from the repository root.

Whole volume, plain (no TTA):
```bash
python src/infer_volume_ink9.py --volume /path/to/VOLUME.zarr --voxel-um 9.362 \
  --ckpts checkpoints/run13_best.pt checkpoints/run17_best.pt checkpoints/run19_best.pt \
  --out outputs/VOLUME_ink.zarr
```

Whole volume, 4x TTA (best held-out score, about 4x slower):
```bash
python src/infer_volume_ink9.py --volume /path/to/VOLUME.zarr --voxel-um 9.362 \
  --ckpts checkpoints/run13_best.pt checkpoints/run17_best.pt checkpoints/run19_best.pt \
  --tta 4 --out outputs/VOLUME_ink_tta4.zarr
```

Z-range (z-ROI), for example the reserved top third of a volume:
```bash
python src/infer_volume_ink9.py --volume /path/to/VOLUME.zarr --voxel-um 9.362 \
  --ckpts checkpoints/run13_best.pt checkpoints/run17_best.pt checkpoints/run19_best.pt \
  --tta 4 --z-range 13893 20840 --out outputs/VOLUME_ink_z13893_20840.zarr
```

Optional: `--surface-out PATH` also writes the writing-surface probability. `--out x.tif` writes a multi-page uint8 TIFF stack instead of OME-Zarr. `--stride`, `--batch`, `--slab`, `--pad edge|zero`, `--skip-empty` and `--overwrite` are also available (`python src/infer_volume_ink9.py --help`).

The prize requires the same method and settings on every scroll, so use one fixed setting (stride, TTA, checkpoints) for all evaluation scrolls.

## Outputs
- `<out>`: OME-Zarr group with array `0`, uint8 = round(ink probability x 255). Shape equals the requested ROI. Output voxel [k, j, i] is input voxel [roi_z0 + k, roi_y0 + j, roi_x0 + i]. Group attributes record the voxel size, ROI origin and stop, input shape, stride, TTA and checkpoints.
- `<out>.meta.json`: the same settings plus crop count, runtime and checkpoint metadata.
- For TIFF output, `<out>.json` holds the attributes.

## Verification status
Verified on CPU with a mock predictor (Dec 24, 2026):
- The blended sliding-window output matched an independent brute-force reference exactly on a synthetic volume.
- Z-range and sub-box outputs matched the same region of the whole-volume output.
- A real CT block (256 x 384 x 384) built from 10 held-out PHerc0139 validation cubes ran end to end, and its TTA4 z-range output matched the whole-volume TTA4 output.

**UNVERIFIED with the real model:**
- loading run13/run17/run19 and the base weights;
- the GPU forward pass and the CPU test path;
- agreement with the cube-level held-out predictions (0.6665 ink AUROC for the blend with TTA4);
- runtime and memory on a full scroll;
- reading remote zarr URLs;
- exported inference-only weights.

Planned check after run20 finishes on the GPU machine (expected about 7 PM ET, Dec 24): run one held-out validation cube as a 128^3 volume and compare it with `eval_3d_val.py` plain and TTA4 on the same cube, then run a block of neighbouring cubes whole and as a z-range.

## Weight export
```bash
python src/export_inference_weights.py \
  --ckpts checkpoints/run13_best.pt checkpoints/run17_best.pt checkpoints/run19_best.pt \
  --out-dir weights/inference
```
This keeps only the `"model"` weights plus metadata and drops the extra `"raw_model"` and `"ema_model"` copies. It checks that every kept tensor is bit-identical and writes `inference_weights_manifest.json`. It never changes the source files.
