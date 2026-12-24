"""3D validation inference check for the native ~9 um ink + surface model.

Held-out validation cubes only (data/train9um/val, minus cubes whose CT cube is also in train, exactly as
train_ink9.py does). Every cube and every extra CT chunk fetched for sliding-window context passes the
reserved-scroll guard (no Grand Prize scroll at all).

Modes
  plain    : one forward pass per 128^3 cube (identical to the training-time evaluate()).
  tta4/8   : in-plane flip / rotation test-time augmentation (probabilities averaged).
  slide    : sliding window, stride 64, over the volume; each window is 128^3 and may extend into
             neighbouring CT chunks (fetched from the public volume and cached locally). Overlapping
             windows are blended with a 3D Hann weight. Only voxels inside the held-out val cubes are scored.
Metrics on supervised voxels: ink AUROC, ink AP, best-threshold Dice/F1 (+ threshold), surface AUROC,
per scroll. Also ink AUROC after ranking scores within each cube (removes cube-to-cube offsets).
"""
from __future__ import annotations
import argparse, itertools, json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import train_ink9 as T  # noqa: E402
from model_ink9 import InkSurfaceNet  # noqa: E402
from reserved_guard import assert_allowed, audit_manifest  # noqa: E402

S3 = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
VOLS = {
    "PHerc0139": f"{S3}/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr",
    "PHerc1667": "https://dl.ash2txt.org/full-scrolls/Scroll4/PHerc1667.volpkg/volumes_zarr/20231117161658.zarr",
}
SIDE = 128


def load_val(data: Path):
    train = T.load_split(data, "train")
    val = T.load_split(data, "val")
    keys = {(i["scroll"], tuple(i["origin_zyx"])) for i in train}
    kept = [i for i in val if (i["scroll"], tuple(i["origin_zyx"])) not in keys]
    local = {}
    for i in train + val:
        local[(i["scroll"],) + tuple(int(v) // SIDE for v in i["origin_zyx"])] = i["file"]
    return kept, local, len(val)


class ChunkStore:
    """128^3 CT chunks (uint8, same conversion as build_dataset_9um) from local npz or the public volume."""

    def __init__(self, local, cache: Path):
        self.local, self.cache = local, cache
        self.mem: dict = {}
        self.arrays: dict = {}
        self.fetched = 0
        self.zeros = 0
        cache.mkdir(parents=True, exist_ok=True)

    def _arr(self, scroll):
        if scroll not in self.arrays:
            import zarr
            self.arrays[scroll] = zarr.open(VOLS[scroll], mode="r")["0"]
        return self.arrays[scroll]

    def get(self, scroll, g):
        key = (scroll,) + tuple(int(v) for v in g)
        if key in self.mem:
            return self.mem[key]
        assert_allowed(scroll, key[1] * SIDE, key[1] * SIDE + SIDE, context=f"eval chunk {key[1:]}")
        if key in self.local:
            ct = np.load(self.local[key])["ct"]
        else:
            cf = self.cache / f"{scroll}_{key[1]}_{key[2]}_{key[3]}.npy"
            if cf.exists():
                ct = np.load(cf)
            else:
                a = self._arr(scroll)
                z0, y0, x0 = (k * SIDE for k in key[1:])
                if z0 >= a.shape[0] or y0 >= a.shape[1] or x0 >= a.shape[2] or min(z0, y0, x0) < 0:
                    ct = np.zeros((SIDE,) * 3, np.uint8)
                    self.zeros += 1
                else:
                    for tries in range(4):
                        try:
                            ct = np.asarray(a[z0:z0 + SIDE, y0:y0 + SIDE, x0:x0 + SIDE])
                            break
                        except Exception:
                            if tries == 3:
                                raise
                            time.sleep(1 + tries)
                    if ct.dtype == np.uint16:
                        ct = (ct >> 8).astype(np.uint8)
                    elif ct.dtype != np.uint8:
                        ct = ct.astype(np.uint8)
                    if ct.shape != (SIDE,) * 3:
                        pad = np.zeros((SIDE,) * 3, np.uint8)
                        pad[:ct.shape[0], :ct.shape[1], :ct.shape[2]] = ct
                        ct = pad
                    self.fetched += 1
                np.save(cf, ct)
        self.mem[key] = ct
        return ct

    def prefetch(self, keys, workers=12):
        todo = [k for k in keys if k not in self.local and not (self.cache / f"{k[0]}_{k[1]}_{k[2]}_{k[3]}.npy").exists()]
        if not todo:
            return 0
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(lambda k: self.get(k[0], k[1:]), todo))
        self.mem.clear()
        return len(todo)

    def window(self, scroll, start):
        start = np.asarray(start, np.int64)
        g0 = start // SIDE
        off = start - g0 * SIDE
        out = np.zeros((SIDE,) * 3, np.uint8)
        for d in itertools.product((0, 1), repeat=3):
            ln = [SIDE - off[a] if d[a] == 0 else off[a] for a in range(3)]
            if min(ln) <= 0:
                continue
            dst0 = [0 if d[a] == 0 else SIDE - off[a] for a in range(3)]
            src0 = [int(off[a]) if d[a] == 0 else 0 for a in range(3)]
            c = self.get(scroll, g0 + np.array(d))
            s_src = tuple(slice(src0[a], src0[a] + int(ln[a])) for a in range(3))
            s_dst = tuple(slice(int(dst0[a]), int(dst0[a]) + int(ln[a])) for a in range(3))
            out[s_dst] = c[s_src]
        return out


def load_model(ckpt: Path):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    dino_ckpt = (ck.get("args") or {}).get("dinovol_ckpt") or None
    dino_tb = int((ck.get("args") or {}).get("dino_tile_batch") or 8)
    dino_mid = tuple(int(s) for s in str((ck.get("args") or {}).get("dino_mid_layers") or "").split(",") if s.strip())
    _args = ck.get("args") or {}
    dino_lora = tuple(int(s) for s in str(_args.get("dino_lora_blocks") or "").split(",") if s.strip())
    if not dino_lora and any(k.startswith("dino_lora.") for k in ck["model"]):
        raise RuntimeError("checkpoint has run13 DINOVOL LoRA weights but no args.dino_lora_blocks")
    if not dino_mid and any(k.startswith("dino_mid_projs.") for k in ck["model"]):
        raise RuntimeError("checkpoint has run11 multi-scale adapter weights but no args.dino_mid_layers")
    m = InkSurfaceNet.from_stos_checkpoint(ROOT / "data" / "models" / "stos-25.57m-linear-fs4.pt", field_stride=4, dinovol_ckpt=dino_ckpt, dino_tile_batch=dino_tb, dino_mid_layers=dino_mid,
                                                     dino_lora_blocks=dino_lora, dino_lora_rank=int(_args.get("dino_lora_rank") or 8),
                                                     dino_lora_alpha=float(_args.get("dino_lora_alpha") or 8.0)).cuda().eval()
    m.load_state_dict(ck["model"], strict=True)
    return m, {k: v for k, v in ck.items() if k != "model"}


def tta_ops(n):
    ops = [(flip, k) for flip in (False, True) for k in range(4)]
    if n == 1:
        return ops[:1]
    if n == 4:
        return [(False, 0), (False, 2), (True, 0), (True, 2)]
    if n == 8:
        return ops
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


@torch.no_grad()
def predict_batch(model, cubes, n_tta, batch=4):
    ops = tta_ops(n_tta)
    acc_i = [np.zeros((SIDE,) * 3, np.float32) for _ in cubes]
    acc_s = [np.zeros((SIDE,) * 3, np.float32) for _ in cubes]
    jobs = [(ci, op) for ci in range(len(cubes)) for op in ops]
    for b0 in range(0, len(jobs), batch):
        jb = jobs[b0:b0 + batch]
        x = np.stack([apply_op(cubes[ci], op) for ci, op in jb]).astype(np.float32) / 255.0
        xt = torch.from_numpy(x).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            li, ls = model(xt, torch.ones(len(jb), device="cuda"))
        pi = torch.sigmoid(li.float()).cpu().numpy()
        ps = torch.sigmoid(ls.float()).cpu().numpy()
        for j, (ci, op) in enumerate(jb):
            acc_i[ci] += invert_op(pi[j], op)
            acc_s[ci] += invert_op(ps[j], op)
    return [a / len(ops) for a in acc_i], [a / len(ops) for a in acc_s]


def exact_auroc(scores, labels):
    return T.auroc(np.asarray(scores, np.float64), np.asarray(labels).astype(bool))


def exact_ap(scores, labels):
    scores = np.asarray(scores, np.float64); labels = np.asarray(labels).astype(bool)
    if labels.sum() == 0:
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    s = scores[order]; l = labels[order]
    idx = np.r_[np.where(np.diff(s))[0], len(s) - 1]
    tp = np.cumsum(l)[idx]; fp = (1 + idx) - tp
    prec = tp / (tp + fp); rec = tp / labels.sum()
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def best_dice(scores, labels, n_thr=400):
    scores = np.asarray(scores, np.float64); labels = np.asarray(labels).astype(bool)
    P = labels.sum()
    order = np.argsort(-scores, kind="mergesort")
    s = scores[order]; l = labels[order]
    tp = np.cumsum(l); k = np.arange(1, len(s) + 1)
    qs = np.unique(np.quantile(s, np.linspace(0.0, 1.0, n_thr)))
    best = (0.0, 0.5, 0.0, 0.0)
    for t in qs:
        j = np.searchsorted(-s, -t, side="right") - 1
        if j < 0:
            continue
        d = 2 * tp[j] / (k[j] + P)
        if d > best[0]:
            best = (float(d), float(t), float(tp[j] / k[j]), float(tp[j] / P))
    return dict(dice=round(best[0], 4), threshold=round(best[1], 4), precision=round(best[2], 4), recall=round(best[3], 4))


def within_cube_rank(scores_list):
    out = []
    for s in scores_list:
        r = np.argsort(np.argsort(s, kind="mergesort"), kind="mergesort").astype(np.float64)
        out.append(r / max(1, len(s) - 1))
    return out


def summarize(cp):
    res = {}
    groups = {"all": list(range(len(cp)))}
    for s in sorted({c["scroll"] for c in cp}):
        groups[s] = [i for i, c in enumerate(cp) if c["scroll"] == s]
    for g, idx in groups.items():
        si = np.concatenate([cp[i]["ink_s"] for i in idx]); yi = np.concatenate([cp[i]["ink_y"] for i in idx])
        ss = np.concatenate([cp[i]["surf_s"] for i in idx]); ys = np.concatenate([cp[i]["surf_y"] for i in idx])
        wr = np.concatenate(within_cube_rank([cp[i]["ink_s"] for i in idx]))
        d = dict(cubes=len(idx), sup_voxels=int(len(si)), ink_base_rate=round(float(yi.mean()), 4),
                 ink_auroc=round(exact_auroc(si, yi), 4), ink_ap=round(exact_ap(si, yi), 4),
                 ink_auroc_within_cube_rank=round(exact_auroc(wr, yi), 4),
                 surface_auroc=round(exact_auroc(ss, ys), 4))
        d.update({"ink_" + k: v for k, v in best_dice(si, yi).items()})
        res[g] = d
    return res


def preview(path, rows):
    S = 128 * 2; pad = 6; head = 18
    ncol = max(len(p) for _, p in rows)
    W = Image.new("RGB", (ncol * (S + pad) + pad, len(rows) * (S + head + pad) + pad), (0, 0, 0))
    dr = ImageDraw.Draw(W)
    for r, (title, panels) in enumerate(rows):
        y = pad + r * (S + head + pad)
        for c, (name, arr) in enumerate(panels):
            x = pad + c * (S + pad)
            W.paste(Image.fromarray(arr.astype(np.uint8)).convert("RGB").resize((S, S), Image.NEAREST), (x, y + head))
            dr.text((x + 2, y + 3), f"{title} | {name}", fill=(255, 255, 0))
    W.save(path)


def proj(vals3d, sup3d):
    v = np.where(sup3d, vals3d, -1.0)
    p = v.max(0)
    return np.where(p < 0, 0, p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "checkpoints" / "run2_best.pt"))
    ap.add_argument("--data", default=str(ROOT / "data" / "train9um"))
    ap.add_argument("--modes", nargs="*", default=["plain", "tta4", "tta8", "slide", "slide_tta4"])
    ap.add_argument("--stride", type=int, default=64)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "eval3d_run2_best"))
    ap.add_argument("--cache", default=str(ROOT / "data" / "eval_ct_cache"))
    ap.add_argument("--tag", default="run2_best")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    val, local, n_val_raw = load_val(Path(a.data))
    audit = audit_manifest([dict(scroll=i["scroll"], origin_zyx=i["origin_zyx"], file=i["name"]) for i in val])
    print(f"val cubes {n_val_raw} -> {len(val)} after dropping cubes also in train; reserved audit {audit}", flush=True)
    store = ChunkStore(local, Path(a.cache))
    model, meta = load_model(Path(a.ckpt))
    print("checkpoint", a.ckpt, "step", meta.get("step"), "ink_auroc", meta.get("ink_auroc"), flush=True)

    cubes = []
    for it in val:
        ct, sup, ink, um = T.get_cube(it)
        st, sm = T.surface_targets(sup, 6.0)
        cubes.append(dict(it=it, scroll=it["scroll"], ct=ct, sup=sup > 0, ink=ink > 0, st=st > 0, sm=sm))

    results = dict(checkpoint=a.ckpt, checkpoint_step=meta.get("step"), val_cubes=len(val), val_cubes_before_dedupe=n_val_raw,
                   reserved_audit=audit, stride=a.stride, modes={})
    preds_for_preview = {}

    def collect(ink_maps, surf_maps):
        cp = []
        for c, pi, ps in zip(cubes, ink_maps, surf_maps):
            m = c["sup"]
            cp.append(dict(scroll=c["scroll"], ink_s=pi[m], ink_y=c["ink"][m], surf_s=ps[c["sm"]], surf_y=c["st"][c["sm"]]))
        return cp

    for mode in [m for m in a.modes if not m.startswith("slide")]:
        n_tta = {"plain": 1, "tta4": 4, "tta8": 8}[mode]
        t0 = time.time()
        ink_maps, surf_maps = [], []
        for b0 in range(0, len(cubes), a.batch):
            pi, ps = predict_batch(model, [c["ct"] for c in cubes[b0:b0 + a.batch]], n_tta, a.batch)
            ink_maps += pi; surf_maps += ps
        dt = time.time() - t0
        results["modes"][mode] = dict(seconds=round(dt, 1), tta=n_tta, metrics=summarize(collect(ink_maps, surf_maps)))
        preds_for_preview[mode] = ink_maps
        print(mode, round(dt, 1), "s", json.dumps(results["modes"][mode]["metrics"]), flush=True)

    slide_modes = [m for m in a.modes if m.startswith("slide")]
    if slide_modes:
        S = a.stride
        offs = list(itertools.product(range(0, SIDE, S), repeat=3))
        need = set()
        for c in cubes:
            o = np.asarray(c["it"]["origin_zyx"], np.int64)
            for off in offs:
                st = o + np.array(off)
                g0 = st // SIDE; rem = st - g0 * SIDE
                for d in itertools.product((0, 1), repeat=3):
                    if all(rem[k] > 0 or d[k] == 0 for k in range(3)):
                        need.add((c["scroll"],) + tuple(int(v) for v in g0 + np.array(d)))
        t0 = time.time()
        n_new = store.prefetch(sorted(need))
        print(f"sliding: {len(offs)} offsets, {len(need)} CT chunks needed, {n_new} fetched from public volumes in {time.time() - t0:.0f}s", flush=True)
        w1 = np.hanning(SIDE + 2)[1:-1]
        hann = (w1[:, None, None] * w1[None, :, None] * w1[None, None, :]).astype(np.float32) + 1e-3
        by_chunk = {}
        for ci, c in enumerate(cubes):
            by_chunk[(c["scroll"],) + tuple(int(v) // SIDE for v in c["it"]["origin_zyx"])] = ci
        for mode in slide_modes:
            n_tta = 4 if mode.endswith("tta4") else 8 if mode.endswith("tta8") else 1
            t0 = time.time()
            acc_i = [np.zeros((SIDE,) * 3, np.float32) for _ in cubes]
            acc_s = [np.zeros((SIDE,) * 3, np.float32) for _ in cubes]
            wsum = [np.zeros((SIDE,) * 3, np.float32) for _ in cubes]
            for off in offs:
                wins, owners = [], []
                for c in cubes:
                    o = np.asarray(c["it"]["origin_zyx"], np.int64)
                    wins.append(store.window(c["scroll"], o + np.array(off)))
                    owners.append((c["scroll"], o + np.array(off)))
                pis, pss = [], []
                for b0 in range(0, len(wins), a.batch):
                    pi, ps = predict_batch(model, wins[b0:b0 + a.batch], n_tta, a.batch)
                    pis += pi; pss += ps
                for wi, (scroll, st) in enumerate(owners):
                    g0 = st // SIDE; rem = st - g0 * SIDE
                    for d in itertools.product((0, 1), repeat=3):
                        if not all(rem[k] > 0 or d[k] == 0 for k in range(3)):
                            continue
                        ck = (scroll,) + tuple(int(v) for v in g0 + np.array(d))
                        ci = by_chunk.get(ck)
                        if ci is None:
                            continue
                        s_win, s_cube = [], []
                        for k in range(3):
                            if d[k] == 0:
                                s_cube.append(slice(int(rem[k]), SIDE)); s_win.append(slice(0, SIDE - int(rem[k])))
                            else:
                                s_cube.append(slice(0, int(rem[k]))); s_win.append(slice(SIDE - int(rem[k]), SIDE))
                        s_win = tuple(s_win); s_cube = tuple(s_cube)
                        w = hann[s_win]
                        acc_i[ci][s_cube] += pis[wi][s_win] * w
                        acc_s[ci][s_cube] += pss[wi][s_win] * w
                        wsum[ci][s_cube] += w
                print(f"  {mode} offset {tuple(off)} done {time.time() - t0:.0f}s", flush=True)
            cov_min = min(float(w.min()) for w in wsum)
            ink_maps = [x / np.maximum(w, 1e-8) for x, w in zip(acc_i, wsum)]
            surf_maps = [x / np.maximum(w, 1e-8) for x, w in zip(acc_s, wsum)]
            dt = time.time() - t0
            results["modes"][mode] = dict(seconds=round(dt, 1), tta=n_tta, offsets=len(offs), min_weight_coverage=cov_min,
                                          metrics=summarize(collect(ink_maps, surf_maps)))
            preds_for_preview[mode] = ink_maps
            print(mode, round(dt, 1), "s", "min coverage", cov_min, json.dumps(results["modes"][mode]["metrics"]), flush=True)
        results["sliding_chunks"] = dict(needed=len(need), fetched=store.fetched, outside_volume_zero=store.zeros)

    if "plain" in results["modes"]:
        ref = T.evaluate(model, val, "one")
        results["training_eval_crosscheck"] = ref
        print("training evaluate() crosscheck", json.dumps(ref), flush=True)

    rows = []
    modes_have = [m for m in ["plain", "tta4", "tta8", "slide", "slide_tta4"] if m in preds_for_preview]
    for s in sorted({c["scroll"] for c in cubes}):
        idx = [i for i, c in enumerate(cubes) if c["scroll"] == s]
        best = max(idx, key=lambda i: int(cubes[i]["ink"].sum()))
        c = cubes[best]
        sup_p = c["sup"].max(0)
        ct_p = proj(c["ct"].astype(np.float32), c["sup"])
        panels = [("CT at surface", np.where(sup_p, ct_p, 40).astype(np.uint8)),
                  ("ink ground truth", np.where(c["ink"].max(0), 255, np.where(sup_p, 70, 20)).astype(np.uint8))]
        for m in modes_have:
            pm = proj(preds_for_preview[m][best], c["sup"])
            panels.append((f"pred ink {m}", np.where(sup_p, np.clip(pm * 255 * 2.0, 0, 255), 0).astype(np.uint8)))
        rows.append((f"{s} {c['it']['name']}", panels))
    png = out / f"{a.tag}_val_preview.png"
    preview(png, rows)
    results["preview_png"] = str(png)
    results["total_seconds"] = round(time.time() - t_all, 1)
    js = out / f"{a.tag}_eval3d_summary.json"
    js.write_text(json.dumps(results, indent=1))
    print("saved", js, png, "total", results["total_seconds"], "s", flush=True)


if __name__ == "__main__":
    main()
