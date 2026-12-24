"""Whole-volume / z-range (z-ROI) inference for the native ~9 um 3D ink model (model_ink9 + prediction blend).

Vesuvius Challenge 3D Ink Detection Prize requirement (scrollprize.org/prizes, read Dec 24, 2026):
  "Include: code, model weights, a script that runs inference on a whole volume or on a z-range of one
  (z-ROI), instructions for running it, ..." and during inference the method "must take a single 3D crop of
  the volume as input, at most 2.5 mm on each side (so 256x256x256 voxels at 9 um is fine)", must not depend
  on a segmentation, mesh or outside information, except "simple blending of overlapping predictions from
  adjacent crops" (and an optional umbilicus file, not used here). The same method and settings must be
  applied unchanged to every scroll.
The rules do not prescribe an output file type. This script writes the ink prediction as an OME-Zarr
(uint8, level 0, axes z, y, x), the same convention as the upstream ScrollPrize stos inference
(repos/villa/vesuvius/src/vesuvius/ink_detection/stos/infer.py: round(clip(prob, 0, 1) * 255)), or as a
multi-page uint8 TIFF stack (--out x.tif). Output voxel [k, j, i] is input-volume voxel
[roi_z0 + k, roi_y0 + j, roi_x0 + i] at level 0 (no resampling, no axis permutation).

What it does
  * Reads the CT volume (local OME-Zarr / zarr directory or public URL; level --level, default 0) lazily.
  * Converts CT to uint8 exactly as build_dataset_9um.py / eval_3d_val.ChunkStore do
    (uint16 >> 8, other dtypes astype uint8); each 128^3 crop is fed as float32 / 255 (eval predict_batch).
  * Slides 128^3 crops (1.0-1.2 mm at 7.9-9.4 um, inside the 2.5 mm limit) on a regular grid with
    --stride (default 64). Grid starts are anchored to the volume origin (multiples of the stride, last
    start shifted back to the volume edge), so a z-ROI gives the same values as the whole-volume run.
    Voxels outside the volume are edge-replicated (--pad edge, default) or zero (--pad zero).
  * Each crop is predicted by every checkpoint (default: run13_best, run17_best, run19_best; the stored
    "model" weights, i.e. exactly what eval_3d_val.load_model / eval_predblend evaluate), with optional
    4x in-plane TTA identical to eval_3d_val (identity, rot180, flip, flip+rot180; probabilities averaged).
    Per-voxel probabilities are averaged across checkpoints (prediction blend, as eval_predblend.py).
  * Overlapping crops are blended with the 3D Hann weight of eval_3d_val's slide mode
    (np.hanning(130)[1:-1] outer product + 1e-3). Spacing input is ones, as in training/eval (spacing_mode "one").
  * Works slab by slab in z and writes each finished slab, so memory stays bounded for whole scrolls.
  * No segmentation, mesh, label or umbilicus is read.

Example (whole volume):
  python src/infer_volume_ink9.py --volume /data/PHercXXXX.zarr --voxel-um 9.362 \
      --ckpts checkpoints/run13_best.pt checkpoints/run17_best.pt checkpoints/run19_best.pt \
      --tta 4 --out outputs/PHercXXXX_ink.zarr
Example (z-range, half-open [z0, z1) in level-0 voxels):
  python src/infer_volume_ink9.py --volume ... --voxel-um 9.362 --z-range 13893 20840 --out ink_top.zarr
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SIDE = 128
MAX_CROP_MM = 2.5


# ----------------------------------------------------------------------------- volume IO
def to_uint8(ct: np.ndarray) -> np.ndarray:
    """Same conversion as build_dataset_9um.process_segment / eval_3d_val.ChunkStore.get."""
    if ct.dtype == np.uint16:
        return (ct >> 8).astype(np.uint8)
    if ct.dtype != np.uint8:
        return ct.astype(np.uint8)
    return ct


class Volume:
    """Lazy 3D CT reader: OME-Zarr group (uses --level), plain zarr array, .npy, or a directory / stack of TIFFs."""

    def __init__(self, path: str, level: int = 0):
        self.path, self.level = str(path), int(level)
        self.kind = None
        p = Path(self.path)
        if p.is_file() and p.suffix == ".npy":
            self.arr = np.load(p, mmap_mode="r")
            self.kind = "npy"
        elif p.is_dir() and any(f.suffix.lower() in (".tif", ".tiff") for f in p.iterdir()):
            import tifffile
            self.files = sorted(f for f in p.iterdir() if f.suffix.lower() in (".tif", ".tiff"))
            s = tifffile.imread(self.files[0]).shape
            self.shape = (len(self.files),) + tuple(s)
            self.dtype = tifffile.imread(self.files[0]).dtype
            self.kind = "tifdir"
            return
        elif p.is_file() and p.suffix.lower() in (".tif", ".tiff"):
            import tifffile
            self.arr = tifffile.imread(p)
            self.kind = "npy"
        else:
            import zarr
            node = zarr.open(self.path, mode="r")
            if hasattr(node, "shape"):
                self.arr = node
            else:
                keys = list(node.array_keys()) if hasattr(node, "array_keys") else list(node.keys())
                key = str(self.level) if str(self.level) in keys else ("0" if "0" in keys else keys[0])
                if str(self.level) not in keys:
                    print(f"warning: level {self.level} not in zarr group keys {keys}; using '{key}'", flush=True)
                self.arr = node[key]
            self.kind = "zarr"
        self.shape = tuple(int(v) for v in self.arr.shape[-3:])
        self.dtype = np.dtype(self.arr.dtype)

    def read(self, z0, z1, y0, y1, x0, x1) -> np.ndarray:
        """Read [z0,z1) x [y0,y1) x [x0,x1), which must lie inside the volume."""
        if self.kind == "tifdir":
            import tifffile
            out = np.stack([tifffile.imread(self.files[z]) for z in range(z0, z1)])
            return np.asarray(out[:, y0:y1, x0:x1])
        a = self.arr
        if a.ndim == 4:
            return np.asarray(a[0, z0:z1, y0:y1, x0:x1])
        return np.asarray(a[z0:z1, y0:y1, x0:x1])


def read_crop(vol: Volume, start, pad_mode: str) -> np.ndarray:
    """128^3 uint8 crop whose origin may lie outside the volume (padded)."""
    start = [int(v) for v in start]
    src, dst = [], []
    for a in range(3):
        s0 = start[a]
        lo, hi = max(s0, 0), min(s0 + SIDE, vol.shape[a])
        if hi <= lo:  # crop completely outside on this axis: clamp to the edge slice
            lo, hi = (0, 1) if s0 < 0 else (vol.shape[a] - 1, vol.shape[a])
        src.append((lo, hi))
        dst.append((lo - s0, hi - s0))
    data = to_uint8(vol.read(src[0][0], src[0][1], src[1][0], src[1][1], src[2][0], src[2][1]))
    full = all(dst[a] == (0, SIDE) for a in range(3))
    if full:
        return np.ascontiguousarray(data)
    out = np.zeros((SIDE,) * 3, np.uint8)
    # place what was read; if the crop was completely outside an axis the read slice is the edge slice
    for a in range(3):
        if dst[a][1] - dst[a][0] != data.shape[a]:
            dst[a] = (dst[a][0], dst[a][0] + data.shape[a])
    out[dst[0][0]:dst[0][1], dst[1][0]:dst[1][1], dst[2][0]:dst[2][1]] = data
    if pad_mode == "edge":
        for a in range(3):
            lo, hi = dst[a]
            if lo > 0:
                idx = [slice(None)] * 3
                src_i = [slice(None)] * 3
                idx[a] = slice(0, lo)
                src_i[a] = slice(lo, lo + 1)
                out[tuple(idx)] = out[tuple(src_i)]
            if hi < SIDE:
                idx = [slice(None)] * 3
                src_i = [slice(None)] * 3
                idx[a] = slice(hi, SIDE)
                src_i[a] = slice(hi - 1, hi)
                out[tuple(idx)] = out[tuple(src_i)]
    return out


# ----------------------------------------------------------------------------- grid / weights
def axis_starts(n: int, stride: int) -> list[int]:
    """Starts anchored at 0 in multiples of stride; the last start is shifted back so the last crop ends at n."""
    if n <= SIDE:
        return [0]
    starts = list(range(0, n - SIDE + 1, stride))
    if starts[-1] != n - SIDE:
        starts.append(n - SIDE)
    return starts


def hann3d() -> np.ndarray:
    """Same 3D Hann blending weight as eval_3d_val.py slide mode."""
    w1 = np.hanning(SIDE + 2)[1:-1]
    return (w1[:, None, None] * w1[None, :, None] * w1[None, None, :]).astype(np.float32) + 1e-3


# ----------------------------------------------------------------------------- TTA (identical to eval_3d_val)
def tta_ops(n):
    if n == 1:
        return [(False, 0)]
    if n == 4:
        return [(False, 0), (False, 2), (True, 0), (True, 2)]
    raise ValueError(n)


def apply_op(x, op):
    flip, k = op
    if flip:
        x = np.flip(x, -1)
    if k:
        x = np.rot90(x, k, (-2, -1))
    return np.ascontiguousarray(x)


def invert_op(x, op):
    flip, k = op
    if k:
        x = np.rot90(x, -k, (-2, -1))
    if flip:
        x = np.flip(x, -1)
    return np.ascontiguousarray(x)


# ----------------------------------------------------------------------------- predictors
class MockPredictor:
    """CPU stand-in for pipeline tests only: ink = blurred CT / 255, surface = CT / 255. Not a trained model."""

    name = "mock"

    def __init__(self):
        self.meta = [{"mock": True}]

    def predict(self, crops, n_tta):
        ops = tta_ops(n_tta)
        ink, surf = [], []
        for c in crops:
            ai = np.zeros((SIDE,) * 3, np.float32)
            for op in ops:
                x = apply_op(c, op).astype(np.float32) / 255.0
                sm = (x + np.roll(x, 1, 0) + np.roll(x, -1, 0) + np.roll(x, 1, 1) + np.roll(x, -1, 1)) / 5.0
                ai += invert_op(sm, op)
            ink.append(ai / len(ops))
            surf.append(c.astype(np.float32) / 255.0)
        return ink, surf


class BlendPredictor:
    """Prediction blend of model_ink9 checkpoints, loaded exactly as eval_3d_val.load_model does."""

    name = "blend"

    def __init__(self, ckpts, device: str, batch: int, stos_ckpt: Path | None, dinovol_ckpt: Path | None):
        import torch
        import model_ink9 as MI
        from model_ink9 import InkSurfaceNet

        self.torch = torch
        self.device = torch.device(device)
        self.batch = max(1, int(batch))
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise SystemExit("CUDA requested but not available. The DINOVOL branch is written for CUDA "
                             "(bfloat16 autocast); use --device cpu only for small tests.")
        # run13/run17/run19 use different LoRA block sets on the shared DINOVOL backbone: same LoRA-union patch
        # as eval_predblend.py so several checkpoints can be loaded in one process.
        def _enable_lora_union(self, blocks):
            blocks = tuple(int(i) for i in blocks)
            depth = len(self.backbone.blocks)
            for i in blocks:
                if not 0 <= i < depth:
                    raise ValueError(f"LoRA block {i} out of range for depth {depth}")
            hooked = getattr(self, "_hooked_lora_blocks", set())
            for i in blocks:
                if i in hooked:
                    continue
                attn = self.backbone.blocks[i].attn
                if attn.qkv is None:
                    raise RuntimeError("LoRA expects a fused qkv projection")
                if attn.q_bias is not None and not attn.qkv_bias_separate:
                    attn.qkv_bias_separate = True
                attn.qkv.register_forward_hook(self._make_lora_hook(f"qkv_{i}"))
                attn.proj.register_forward_hook(self._make_lora_hook(f"proj_{i}"))
                hooked.add(i)
            self._hooked_lora_blocks = hooked
            self._lora_hooks_installed = True
            self.lora_blocks = tuple(sorted(set(self.lora_blocks) | set(blocks)))

        def _make_lora_hook_safe(self, name):
            def hook(module, inputs, output):
                bank = self.active_lora
                if bank is None or not hasattr(bank, name):
                    return output
                delta = getattr(bank, name)(inputs[0])
                return output + delta.to(output.dtype)
            return hook

        MI.FrozenDinoVol.enable_lora = _enable_lora_union
        MI.FrozenDinoVol._make_lora_hook = _make_lora_hook_safe
        self._dino_cache = MI._DINO_CACHE
        if self.device.type == "cpu":
            _orig_cuda = torch.nn.Module.cuda
            torch.nn.Module.cuda = lambda mod, *a_, **k_: mod  # construction-time .cuda() -> stay on CPU
            self._orig_cuda = _orig_cuda

        stos_path = Path(stos_ckpt) if stos_ckpt else ROOT / "data" / "models" / "stos-25.57m-linear-fs4.pt"
        if not stos_path.exists():
            raise SystemExit(f"stos checkpoint not found: {stos_path} (pass --stos-ckpt)")
        self.models, self.meta = [], []
        for c in ckpts:
            ck = torch.load(c, map_location="cpu", weights_only=False)
            args = ck.get("args") or {}
            dino = dinovol_ckpt or args.get("dinovol_ckpt") or None
            if dino:
                dino = Path(str(dino).replace("\\", "/"))
                if not dino.is_absolute() and not dino.exists():
                    dino = ROOT / dino
                if not Path(dino).exists():
                    raise SystemExit(f"DINOVOL checkpoint not found: {dino} (pass --dinovol-ckpt)")
            dino_tb = int(args.get("dino_tile_batch") or 8)
            dino_mid = tuple(int(s) for s in str(args.get("dino_mid_layers") or "").split(",") if s.strip())
            dino_lora = tuple(int(s) for s in str(args.get("dino_lora_blocks") or "").split(",") if s.strip())
            if not dino_lora and any(k.startswith("dino_lora.") for k in ck["model"]):
                raise RuntimeError("checkpoint has run13 DINOVOL LoRA weights but no args.dino_lora_blocks")
            if not dino_mid and any(k.startswith("dino_mid_projs.") for k in ck["model"]):
                raise RuntimeError("checkpoint has run11 multi-scale adapter weights but no args.dino_mid_layers")
            m = InkSurfaceNet.from_stos_checkpoint(
                stos_path, field_stride=4, dinovol_ckpt=dino, dino_tile_batch=dino_tb, dino_mid_layers=dino_mid,
                dino_lora_blocks=dino_lora, dino_lora_rank=int(args.get("dino_lora_rank") or 8),
                dino_lora_alpha=float(args.get("dino_lora_alpha") or 8.0))
            m.load_state_dict(ck["model"], strict=True)
            m = m.eval()
            self.models.append(m)
            self.meta.append(dict(ckpt=str(c), step=ck.get("step"), best_kind=ck.get("best_kind"),
                                  spacing_mode=args.get("spacing_mode"), dino_lora_blocks=list(dino_lora)))
            print("loaded", c, "step", ck.get("step"), "kind", ck.get("best_kind"), flush=True)
        if self.device.type == "cpu":
            self._patch_dino_for_cpu()
        for m in self.models:
            m.to(self.device)

    def _patch_dino_for_cpu(self):
        """model_ink9.FrozenDinoVol hard-codes .cuda() and CUDA autocast. For CPU tests only, move the frozen
        DINOVOL backbone to CPU float32 and run its forward without autocast."""
        import types
        torch = self.torch
        for d in self._dino_cache.values():
            d.backbone = d.backbone.float().cpu()

            def extract(self, ct_BDHW, with_mid=False):
                B, D, H, W = ct_BDHW.shape
                if (D, H, W) != (128, 128, 128) or self.patch_size != 8:
                    raise ValueError(f"FrozenDinoVol expects 128^3 input with patch_size=8, got {(D, H, W)}")
                mean = ct_BDHW.mean(dim=(1, 2, 3), keepdim=True)
                std = ct_BDHW.std(dim=(1, 2, 3), keepdim=True).clamp(min=1e-6)
                x = ((ct_BDHW - mean) / std).float()
                tiles = x.view(B, 2, 64, 2, 64, 2, 64).permute(0, 1, 3, 5, 2, 4, 6).reshape(B * 8, 1, 64, 64, 64)
                outs = []
                self._mid_out.clear()
                with torch.no_grad():
                    for i in range(0, B * 8, self.tile_batch):
                        outs.append(self._forward_blocks(tiles[i:i + self.tile_batch], False))
                tok = torch.cat(outs, dim=0)
                feat = self._tokens_to_grid(tok, B)
                if not with_mid:
                    return feat
                mids = []
                for i in self.mid_layers:
                    mt = torch.cat(self._mid_out.pop(i), dim=0)[:, self.num_prefix_tokens:]
                    mids.append(self._tokens_to_grid(mt, B))
                return feat, mids

            d.extract = types.MethodType(extract, d)
        torch.nn.Module.cuda = self._orig_cuda

    def _forward(self, model, x_np):
        torch = self.torch
        xt = torch.from_numpy(x_np).to(self.device)
        with torch.no_grad():
            if self.device.type == "cuda":
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    li, ls = model(xt, torch.ones(len(x_np), device=self.device))
            else:
                li, ls = model(xt, torch.ones(len(x_np), device=self.device))
        return torch.sigmoid(li.float()).cpu().numpy(), torch.sigmoid(ls.float()).cpu().numpy()

    def predict(self, crops, n_tta):
        ops = tta_ops(n_tta)
        n = len(crops)
        acc_i = np.zeros((len(self.models), n) + (SIDE,) * 3, np.float32)
        acc_s = np.zeros_like(acc_i)
        jobs = [(ci, oi) for ci in range(n) for oi in range(len(ops))]
        for mi, model in enumerate(self.models):
            for b0 in range(0, len(jobs), self.batch):
                jb = jobs[b0:b0 + self.batch]
                x = np.stack([apply_op(crops[ci], ops[oi]) for ci, oi in jb]).astype(np.float32) / 255.0
                pi, ps = self._forward(model, x)
                for j, (ci, oi) in enumerate(jb):
                    acc_i[mi, ci] += invert_op(pi[j], ops[oi])
                    acc_s[mi, ci] += invert_op(ps[j], ops[oi])
        acc_i /= len(ops)
        acc_s /= len(ops)
        blend_i = acc_i.mean(0)
        blend_s = acc_s.mean(0)
        return [blend_i[k] for k in range(n)], [blend_s[k] for k in range(n)]


# ----------------------------------------------------------------------------- output writers
class ZarrWriter:
    def __init__(self, path: Path, shape, overwrite: bool, attrs: dict):
        import zarr
        if path.exists() and not overwrite:
            raise SystemExit(f"output exists: {path} (pass --overwrite)")
        self.path = path
        chunks = tuple(min(128, s) for s in shape)
        try:
            g = zarr.open_group(str(path), mode="w" if overwrite else "w-")
            self.a = g.create_array("0", shape=shape, chunks=chunks, dtype="uint8")
            ver = 3
        except Exception:
            g = zarr.open_group(str(path), mode="w")
            self.a = g.create_dataset("0", shape=shape, chunks=chunks, dtype="uint8", overwrite=True)
            ver = 2
        ms = [{"version": "0.4", "name": path.stem, "axes": [{"name": a, "type": "space", "unit": "micrometer"}
                                                             for a in ("z", "y", "x")],
               "datasets": [{"path": "0", "coordinateTransformations": [
                   {"type": "scale", "scale": [attrs["voxel_um"]] * 3},
                   {"type": "translation", "translation": [float(v) * attrs["voxel_um"] for v in attrs["roi_origin_zyx"]]}]}]}]
        try:
            g.attrs["multiscales"] = ms
            for k, v in attrs.items():
                g.attrs[k] = v
            self.a.attrs["_ARRAY_DIMENSIONS"] = ["z", "y", "x"]
        except Exception as e:  # attrs are convenience only
            print("warning: could not write zarr attrs:", e, flush=True)
        self.ver = ver

    def write_slab(self, z0, slab_u8):
        self.a[z0:z0 + slab_u8.shape[0]] = slab_u8

    def close(self):
        pass


class TiffWriter:
    def __init__(self, path: Path, shape, overwrite: bool, attrs: dict):
        import tifffile
        if path.exists() and not overwrite:
            raise SystemExit(f"output exists: {path} (pass --overwrite)")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.tf = tifffile.TiffWriter(str(path), bigtiff=int(np.prod(shape)) > 2**31)
        self.n = 0
        self.shape = shape
        Path(str(path) + ".json").write_text(json.dumps(attrs, indent=1))

    def write_slab(self, z0, slab_u8):
        assert z0 == self.n, "TIFF slabs must be written in order"
        for k in range(slab_u8.shape[0]):
            self.tf.write(slab_u8[k], photometric="minisblack", contiguous=True)
        self.n += slab_u8.shape[0]

    def close(self):
        self.tf.close()


# ----------------------------------------------------------------------------- main
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--volume", required=True, help="CT volume: OME-Zarr / zarr dir or URL, .npy, .tif, or dir of .tif slices")
    ap.add_argument("--level", type=int, default=0, help="zarr pyramid level (default 0 = full resolution)")
    ap.add_argument("--voxel-um", type=float, required=True, help="voxel size of the chosen level in micrometers")
    ap.add_argument("--ckpts", nargs="+", default=[str(ROOT / "checkpoints" / f) for f in
                                                   ("run13_best.pt", "run17_best.pt", "run19_best.pt")])
    ap.add_argument("--stos-ckpt", default=None)
    ap.add_argument("--dinovol-ckpt", default=None, help="override the DINOVOL path stored in the checkpoints")
    ap.add_argument("--out", required=True, help="output ink prediction: *.zarr (OME-Zarr uint8) or *.tif (uint8 stack)")
    ap.add_argument("--surface-out", default=None, help="optional: also write the writing-surface probability")
    ap.add_argument("--z-range", type=int, nargs=2, default=None, metavar=("Z0", "Z1"), help="z-ROI, half-open, level-0 voxels")
    ap.add_argument("--bbox", type=int, nargs=6, default=None, metavar=("Z0", "Y0", "X0", "Z1", "Y1", "X1"),
                    help="optional sub-box (half-open); default whole volume")
    ap.add_argument("--stride", type=int, default=64)
    ap.add_argument("--tta", type=int, choices=(1, 4), default=1, help="1 = plain, 4 = in-plane flip/rot180 TTA")
    ap.add_argument("--batch", type=int, default=2, help="crops per forward pass (TTA views count separately)")
    ap.add_argument("--pad", choices=("edge", "zero"), default="edge")
    ap.add_argument("--slab", type=int, default=128, help="output z-slab height processed/written at once")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--mock", action="store_true", help="pipeline test only: replace the model with a CT blur")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--skip-empty", action="store_true", help="write zeros for crops whose CT is entirely 0 (masked outside)")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    t_all = time.time()
    crop_mm = SIDE * a.voxel_um / 1000.0
    if crop_mm > MAX_CROP_MM:
        raise SystemExit(f"128 voxels = {crop_mm:.3f} mm exceeds the 2.5 mm prize limit at {a.voxel_um} um")
    if not 1 <= a.stride <= SIDE:
        raise SystemExit("--stride must be in [1, 128]")
    vol = Volume(a.volume, a.level)
    Z, Y, X = vol.shape
    roi = [0, 0, 0, Z, Y, X]
    if a.bbox is not None:
        roi = list(a.bbox)
    if a.z_range is not None:
        roi[0], roi[3] = a.z_range
    z0, y0, x0, z1, y1, x1 = [int(v) for v in roi]
    z0, y0, x0 = max(z0, 0), max(y0, 0), max(x0, 0)
    z1, y1, x1 = min(z1, Z), min(y1, Y), min(x1, X)
    if z1 <= z0 or y1 <= y0 or x1 <= x0:
        raise SystemExit(f"empty ROI {roi} for volume shape {vol.shape}")
    out_shape = (z1 - z0, y1 - y0, x1 - x0)

    if a.mock:
        pred = MockPredictor()
    else:
        pred = BlendPredictor(a.ckpts, a.device, a.batch, a.stos_ckpt, a.dinovol_ckpt)

    sz, sy, sx = axis_starts(Z, a.stride), axis_starts(Y, a.stride), axis_starts(X, a.stride)
    w = hann3d()
    attrs = dict(voxel_um=float(a.voxel_um), roi_origin_zyx=[z0, y0, x0], roi_stop_zyx=[z1, y1, x1],
                 input_shape_zyx=[Z, Y, X], input_level=a.level, crop_side=SIDE, stride=a.stride, tta=a.tta,
                 blend="mean of per-voxel probabilities over checkpoints; 3D Hann weighted tiling of crops",
                 checkpoints=[str(c) for c in a.ckpts] if not a.mock else ["mock"], predictor=pred.name,
                 value="uint8 = round(ink probability * 255)")
    out = Path(a.out)
    writer = (TiffWriter if out.suffix.lower() in (".tif", ".tiff") else ZarrWriter)(out, out_shape, a.overwrite, attrs)
    swriter = None
    if a.surface_out:
        so = Path(a.surface_out)
        swriter = (TiffWriter if so.suffix.lower() in (".tif", ".tiff") else ZarrWriter)(so, out_shape, a.overwrite, attrs)

    n_crops_total = 0
    zs_all = [s for s in sz if s < z1 and s + SIDE > z0]
    ys_all = [s for s in sy if s < y1 and s + SIDE > y0]
    xs_all = [s for s in sx if s < x1 and s + SIDE > x0]
    print(f"volume {vol.shape} {vol.dtype}; ROI z[{z0},{z1}) y[{y0},{y1}) x[{x0},{x1}); "
          f"grid {len(zs_all)}x{len(ys_all)}x{len(xs_all)} crops of {SIDE}^3 ({crop_mm:.3f} mm), stride {a.stride}, tta {a.tta}",
          flush=True)

    slab = max(1, int(a.slab))

    def overlap(c, lo, hi, o_lo):
        """crop [c, c+SIDE) vs target [lo, hi): returns crop-local [a0, a1) and output [a0-o_lo, a1-o_lo)."""
        a0, a1 = max(c, lo), min(c + SIDE, hi)
        return a0 - c, a1 - c, a0 - o_lo, a1 - o_lo

    for sz0 in range(z0, z1, slab):
        sz1 = min(z1, sz0 + slab)
        zsl = [s for s in zs_all if s < sz1 and s + SIDE > sz0]
        acc_i = np.zeros((sz1 - sz0, y1 - y0, x1 - x0), np.float32)
        acc_s = np.zeros_like(acc_i) if swriter else None
        wsum = np.zeros_like(acc_i)
        batch_crops: list = []
        batch_pos: list = []

        def add(pos, p_i, p_s):
            cz, cy, cx = pos
            cz0, cz1, oz0, oz1 = overlap(cz, sz0, sz1, sz0)
            cy0, cy1, oy0, oy1 = overlap(cy, y0, y1, y0)
            cx0, cx1, ox0, ox1 = overlap(cx, x0, x1, x0)
            if cz1 <= cz0 or cy1 <= cy0 or cx1 <= cx0:
                return
            ww = w[cz0:cz1, cy0:cy1, cx0:cx1]
            acc_i[oz0:oz1, oy0:oy1, ox0:ox1] += p_i[cz0:cz1, cy0:cy1, cx0:cx1] * ww
            if acc_s is not None:
                acc_s[oz0:oz1, oy0:oy1, ox0:ox1] += p_s[cz0:cz1, cy0:cy1, cx0:cx1] * ww
            wsum[oz0:oz1, oy0:oy1, ox0:ox1] += ww

        def flush():
            if not batch_crops:
                return
            pi, ps = pred.predict(batch_crops, a.tta)
            for pos, p_i, p_s in zip(batch_pos, pi, ps):
                add(pos, p_i, p_s)
            batch_crops.clear()
            batch_pos.clear()

        zeros = np.zeros((SIDE,) * 3, np.float32)
        for cz in zsl:
            for cy in ys_all:
                for cx in xs_all:
                    c = read_crop(vol, (cz, cy, cx), a.pad)
                    n_crops_total += 1
                    if a.skip_empty and not c.any():
                        flush()
                        add((cz, cy, cx), zeros, zeros)
                        continue
                    batch_crops.append(c)
                    batch_pos.append((cz, cy, cx))
                    if len(batch_crops) >= max(1, a.batch):
                        flush()
        flush()
        cov = float(wsum.min())
        if cov <= 0:
            raise RuntimeError("some output voxels were not covered by any crop")
        ink = acc_i / np.maximum(wsum, 1e-8)
        writer.write_slab(sz0 - z0, np.rint(np.clip(ink, 0, 1) * 255.0).astype(np.uint8))
        if swriter is not None:
            swriter.write_slab(sz0 - z0, np.rint(np.clip(acc_s / np.maximum(wsum, 1e-8), 0, 1) * 255.0).astype(np.uint8))
        print(f"  slab z[{sz0},{sz1}) done, min blend weight {cov:.4g}, crops so far {n_crops_total}, "
              f"{time.time() - t_all:.0f}s", flush=True)
    writer.close()
    if swriter is not None:
        swriter.close()
    meta = dict(attrs, output=str(out), crops=n_crops_total, seconds=round(time.time() - t_all, 1),
                checkpoint_meta=pred.meta)
    Path(str(out) + ".meta.json").write_text(json.dumps(meta, indent=1, default=str))
    print("saved", out, "crops", n_crops_total, "in", round(time.time() - t_all, 1), "s", flush=True)


if __name__ == "__main__":
    main()
