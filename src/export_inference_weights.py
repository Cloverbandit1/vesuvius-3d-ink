"""Export inference-only weights from training checkpoints.

Training "best" checkpoints (train_ink9.py) store three copies of the weights: "model" (the weights that
eval_3d_val.load_model, eval_predblend.py and infer_volume_ink9.py actually load), plus "raw_model" and
"ema_model". They hold no optimizer state. This script keeps only "model" plus the metadata inference needs
("args" with the DINOVOL / LoRA settings, step, best_kind, ink_auroc), checks that every kept tensor is
bit-identical to the source, and writes a JSON manifest with SHA-256 hashes and sizes.

The source files are opened read-only and never modified. Existing outputs are not overwritten unless
--overwrite is given.

Usage (on the machine that holds the checkpoints, only when no training job needs the machine):
  python src/export_inference_weights.py \
      --ckpts checkpoints/run13_best.pt checkpoints/run17_best.pt checkpoints/run19_best.pt \
      --out-dir weights/inference
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

KEEP_META = ("step", "ink_auroc", "best_kind", "raw_ink_auroc", "ema_ink_auroc", "soup_snapshots", "soup_steps")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def tensor_bytes(sd: dict) -> int:
    return int(sum(v.numel() * v.element_size() for v in sd.values() if torch.is_tensor(v)))


def export_one(src: Path, dst: Path, overwrite: bool) -> dict:
    if dst.exists() and not overwrite:
        raise SystemExit(f"output exists: {dst} (pass --overwrite)")
    if dst.resolve() == src.resolve():
        raise SystemExit(f"refusing to overwrite the source checkpoint {src}")
    ck = torch.load(src, map_location="cpu", weights_only=False)
    if "model" not in ck:
        raise SystemExit(f"{src}: no 'model' key; keys = {sorted(ck)}")
    model = {k: (v.detach().cpu().clone() if torch.is_tensor(v) else v) for k, v in ck["model"].items()}
    out = {"model": model, "args": dict(ck.get("args") or {}), "format": "inference-only",
           "source_file": src.name, "source_sha256": sha256(src)}
    for k in KEEP_META:
        if k in ck:
            out[k] = ck[k]
    dropped = sorted(k for k in ck if k not in ("model", "args") and k not in KEEP_META)
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, dst)

    # verify: reload and compare every tensor bit for bit
    rl = torch.load(dst, map_location="cpu", weights_only=False)
    if set(rl["model"]) != set(ck["model"]):
        raise RuntimeError(f"{dst}: key set changed")
    bad = [k for k, v in ck["model"].items()
           if torch.is_tensor(v) and (rl["model"][k].dtype != v.dtype or not torch.equal(rl["model"][k].cpu(), v.cpu()))]
    if bad:
        raise RuntimeError(f"{dst}: {len(bad)} tensors differ after export, e.g. {bad[:3]}")
    if dict(rl.get("args") or {}) != dict(ck.get("args") or {}):
        raise RuntimeError(f"{dst}: args changed")
    return dict(source=str(src), source_bytes=src.stat().st_size, source_sha256=out["source_sha256"],
                output=str(dst), output_bytes=dst.stat().st_size, output_sha256=sha256(dst),
                model_tensor_bytes=tensor_bytes(model), model_tensors=len(model),
                source_keys=sorted(ck), dropped_keys=dropped, step=ck.get("step"), best_kind=ck.get("best_kind"),
                verified_bit_identical=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--suffix", default="_inference", help="output name = <stem><suffix>.pt")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    out_dir = Path(a.out_dir)
    rows = []
    for c in a.ckpts:
        src = Path(c)
        row = export_one(src, out_dir / f"{src.stem}{a.suffix}.pt", a.overwrite)
        rows.append(row)
        print(json.dumps(row), flush=True)
    man = out_dir / "inference_weights_manifest.json"
    man.write_text(json.dumps(dict(files=rows), indent=1))
    print("saved", man, flush=True)


if __name__ == "__main__":
    main()
