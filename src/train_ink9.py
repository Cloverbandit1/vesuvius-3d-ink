"""Smoke / full training for the native ~9 um 3D ink + writing-surface model.

Data: 128^3 cubes from src/build_dataset_9um.py (organizer 20260918 labels mapped into 3D).
Labels are sparse surface points: loss is computed ONLY on supervised voxels (sup==1) for ink,
and for the surface head positives = sup voxels, negatives = voxels >= --neg-dist from any sup voxel
within the cube (ambiguous band ignored).
Every cube is re-checked against the reserved-region guard before use.
"""
from __future__ import annotations
import argparse, csv, json, math, os, queue, random, sys, threading, time
from pathlib import Path
import numpy as np
import torch
import copy
from torch.nn import functional as F
from scipy.ndimage import gaussian_filter
from scipy.ndimage import distance_transform_edt
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from model_ink9 import InkSurfaceNet  # noqa: E402
from reserved_guard import assert_allowed, audit_manifest  # noqa: E402
from solving_feed import feed  # noqa: E402


def load_split(data: Path, split: str):
    items = []
    for f in sorted((data / split).glob("*.npz")):
        scroll = f.name.split("_")[0]
        d = np.load(f)
        o = d["origin_zyx"].tolist()
        assert_allowed(scroll, o[0], o[0] + 128, context=f.name)
        items.append(dict(file=str(f), scroll=scroll, origin_zyx=o, name=f.name))
    return items


def get_cube(item):
    d = np.load(item["file"])
    return d["ct"], d["sup"], d["ink"], float(d["voxel_um"])


def surface_targets(sup, neg_dist):
    dist = distance_transform_edt(sup == 0)
    tgt = np.zeros(sup.shape, np.float32)
    mask = np.zeros(sup.shape, bool)
    tgt[sup > 0] = 1.0
    mask |= sup > 0
    mask |= dist >= neg_dist
    return tgt, mask


def augment(ct, sup, ink, rng):
    for ax in range(3):
        if rng.random() < 0.5:
            ct, sup, ink = (np.flip(a, ax) for a in (ct, sup, ink))
    k = rng.integers(0, 4)
    if k:
        ct, sup, ink = (np.rot90(a, k, (1, 2)) for a in (ct, sup, ink))
    return ct.copy(), sup.copy(), ink.copy()


PSEUDO = None  # run20: dict(coords={cube name: (N,3) int array}, ...) or None = off (run19 behaviour)


def load_pseudo(pseudo_dir, train_items):
    """run20: load unlabeled-surface-voxel sidecars for TRAIN cubes only (never validation)."""
    coords, missing, total = {}, 0, 0
    rows = []
    for it in train_items:
        o = it["origin_zyx"]
        assert_allowed(it["scroll"], o[0], o[0] + 128, context="pseudo " + it["name"])
        f = Path(pseudo_dir) / it["name"]
        if not f.exists():
            missing += 1
            continue
        c = np.load(f)["coords"].astype(np.int64).reshape(-1, 3)
        if len(c):
            coords[it["name"]] = c
            total += len(c)
        rows.append(dict(scroll=it["scroll"], origin_zyx=o, file=it["name"]))
    audit = audit_manifest(rows)
    return coords, dict(sidecars=len(rows), missing=missing, voxels=total, reserved_audit=audit)


def augment_record(ct, sup, ink, rng):
    """Same random draws and ops as augment(), also returning the flip axes and rotation count."""
    flips = []
    for ax in range(3):
        if rng.random() < 0.5:
            flips.append(ax)
            ct, sup, ink = (np.flip(a, ax) for a in (ct, sup, ink))
    k = int(rng.integers(0, 4))
    if k:
        ct, sup, ink = (np.rot90(a, k, (1, 2)) for a in (ct, sup, ink))
    return ct.copy(), sup.copy(), ink.copy(), flips, k


def transform_coords(c, flips, k, n=128):
    """Apply the flips / rot90 recorded by augment_record to local zyx coordinates."""
    c = c.copy()
    for ax in flips:
        c[:, ax] = n - 1 - c[:, ax]
    y, x = c[:, 1].copy(), c[:, 2].copy()
    for _ in range(k):
        y, x = n - 1 - x, y
    c[:, 1], c[:, 2] = y, x
    return c


def intensity_jitter(x, rng, amount):
    """Light brightness/contrast jitter on a CT cube already scaled to [0, 1]. Labels are untouched."""
    if amount <= 0:
        return x
    contrast = 1.0 + rng.uniform(-amount, amount)
    brightness = rng.uniform(-amount, amount)
    mean = float(x.mean())
    return np.clip((x - mean) * contrast + mean + brightness, 0.0, 1.0).astype(np.float32)


NO_EXTRA_AUG = dict(noise=0.0, gamma=0.0, cutout=0.0, cutout_size=(8, 32), blur=0.0, blur_sigma=0.8)


def extra_intensity_aug(x, rng, cfg):
    """run3 CT-only augmentations on a cube scaled to [0, 1]: mild gamma shift, mild Gaussian noise,
    random 3D cutout (box replaced by the cube mean = 'intensity drop'), optional light blur. Labels untouched."""
    if cfg is None:
        return x
    if cfg["gamma"] > 0 and rng.random() < 0.5:
        g = float(np.exp(rng.uniform(-cfg["gamma"], cfg["gamma"])))  # gamma in [e^-g, e^g], e.g. ~0.85-1.17 for 0.16
        x = np.power(np.clip(x, 0.0, 1.0), g)
    if cfg["blur"] > 0 and rng.random() < cfg["blur"]:
        x = gaussian_filter(x, sigma=cfg["blur_sigma"])
    if cfg["noise"] > 0 and rng.random() < 0.5:
        x = x + rng.normal(0.0, cfg["noise"], size=x.shape).astype(np.float32)
    if cfg["cutout"] > 0 and rng.random() < cfg["cutout"]:
        lo, hi = cfg["cutout_size"]
        fill = float(x.mean())
        for _ in range(int(rng.integers(1, 3))):  # 1-2 boxes
            sz = [int(rng.integers(lo, hi + 1)) for _ in range(3)]
            st = [int(rng.integers(0, x.shape[d] - sz[d] + 1)) for d in range(3)]
            x[st[0]:st[0] + sz[0], st[1]:st[1] + sz[1], st[2]:st[2] + sz[2]] = fill
    return np.clip(x, 0.0, 1.0).astype(np.float32)


def prepare_batch(items, idx, rng, neg_dist, train, do_aug=True, jitter=0.0, extra=None):
    """CPU side of batch building (load, optional augmentation, surface targets). Returns numpy arrays."""
    xs, sups, inks, sts, sms, sps = [], [], [], [], [], []
    uns_list = []
    for i in idx:
        ct, sup, ink, um = get_cube(items[i])
        flips, krot = [], 0
        if train and do_aug:
            if PSEUDO is None:
                ct, sup, ink = augment(ct, sup, ink, rng)
            else:
                ct, sup, ink, flips, krot = augment_record(ct, sup, ink, rng)
        if PSEUDO is not None:
            um_mask = np.zeros(sup.shape, np.float32)
            if train:
                c = PSEUDO["coords"].get(items[i]["name"])
                if c is not None:
                    c = transform_coords(c, flips, krot, sup.shape[0])
                    um_mask[c[:, 0], c[:, 1], c[:, 2]] = 1.0
                um_mask[sup > 0] = 0.0
            uns_list.append(um_mask)
        st, sm = surface_targets(sup, neg_dist)
        x = ct.astype(np.float32) / 255.0
        if train and do_aug and jitter > 0:
            x = intensity_jitter(x, rng, jitter)
        if train and do_aug and extra is not None:
            x = extra_intensity_aug(x, rng, extra)
        xs.append(x); sups.append(sup.astype(np.float32)); inks.append(ink.astype(np.float32))
        sts.append(st); sms.append(sm); sps.append(um / 2.4)
    out = (np.stack(xs), np.stack(sups), np.stack(inks), np.stack(sts), np.stack(sms),
           np.asarray(sps, dtype=np.float32))
    if PSEUDO is not None:
        out = out + (np.stack(uns_list),)
    return out


def to_cuda(arrays):
    ts = tuple(torch.from_numpy(a).cuda() for a in arrays)
    return ts if len(ts) != 6 else ts


def batch_tensors(items, idx, rng, neg_dist, train, do_aug=True, jitter=0.0, extra=None):
    return to_cuda(prepare_batch(items, idx, rng, neg_dist, train, do_aug, jitter, extra))


def draw_indices(rng, n_items, batch, probs=None):
    """Uniform draw (run2 behaviour) unless per-cube sampling probabilities are given (balanced scrolls)."""
    if probs is None:
        return rng.integers(0, n_items, batch)
    return rng.choice(n_items, size=batch, replace=True, p=probs)


class DecoderDropout:
    """Applies Dropout3d to the backbone decoder's feature field during training only.
    Implemented as a forward hook so no module is added and checkpoint keys stay identical to run2."""

    def __init__(self, model, p):
        self.p = float(p)
        self.handle = model.backbone.decoder.register_forward_hook(self._hook) if p > 0 else None

    def _hook(self, module, inputs, output):
        if module.training and self.p > 0:
            return F.dropout3d(output, p=self.p, training=True)
        return output


@torch.no_grad()
def ema_update(ema, model, decay):
    msd = model.state_dict()
    for k, v in ema.state_dict().items():
        src_v = msd[k]
        if v.dtype.is_floating_point:
            v.mul_(decay).add_(src_v.detach(), alpha=1.0 - decay)
        else:
            v.copy_(src_v)


class ThreadPrefetcher:
    """Background-thread batch prefetcher (no child processes, so safe on Windows).

    Draws the same random cube indices from the same seeded generator, in the same order, as the
    non-prefetch path, and augments each batch with its own generator seeded from the run seed, so
    results do not depend on thread timing. The queue is bounded (depth batches), so RAM stays flat.
    """

    def __init__(self, items, n_items, batch, index_rng, seed, neg_dist, do_aug, jitter, depth=2, probs=None, extra=None):
        self.probs, self.extra = probs, extra
        self.items, self.n_items, self.batch = items, n_items, batch
        self.index_rng = index_rng
        self.aug_rng = np.random.default_rng(seed + 1000003)
        self.neg_dist, self.do_aug, self.jitter = neg_dist, do_aug, jitter
        self.q = queue.Queue(maxsize=max(1, depth))
        self.stop = threading.Event()
        self.err = None
        self.t = threading.Thread(target=self._run, name="prefetch", daemon=True)
        self.t.start()

    def _put(self, obj):
        while not self.stop.is_set():
            try:
                self.q.put(obj, timeout=0.5)
                return
            except queue.Full:
                continue

    def _run(self):
        try:
            while not self.stop.is_set():
                idx = draw_indices(self.index_rng, self.n_items, self.batch, self.probs)
                self._put(prepare_batch(self.items, idx, self.aug_rng, self.neg_dist, True, self.do_aug, self.jitter, self.extra))
        except BaseException as e:  # surface loader errors to the main thread
            self.err = e
            self._put(None)

    def next(self):
        while True:
            try:
                obj = self.q.get(timeout=1.0)
                break
            except queue.Empty:
                if not self.t.is_alive() and self.q.empty():
                    raise RuntimeError(f"prefetch thread died: {self.err!r}")
        if obj is None:
            raise RuntimeError(f"prefetch failed: {self.err!r}")
        return to_cuda(obj)

    def close(self):
        self.stop.set()


def masked_bce(logit, target, mask, pos_weight=None, smoothing=0.0):
    if smoothing > 0:
        target = target * (1.0 - smoothing) + 0.5 * smoothing
    l = F.binary_cross_entropy_with_logits(logit.float(), target, reduction="none", pos_weight=pos_weight)
    m = mask.float()
    return (l * m).sum() / m.sum().clamp(min=1.0)


def hardneg_loss(logit, target, sup, frac):
    """run12: online hard-negative mining. BCE-toward-0 (softplus) on the top frac of supervised
    non-ink voxels with the highest ink logits, to suppress false ink spikes on blank papyrus."""
    neg = (sup > 0) & (target < 0.5)
    l = F.softplus(logit.float())[neg]
    if l.numel() == 0:
        return logit.float().sum() * 0.0
    k = max(1, int(l.numel() * frac))
    return torch.topk(l, k, sorted=False).values.mean()


def dice_loss(logit, target, mask):
    p = torch.sigmoid(logit.float()) * mask
    t = target * mask
    inter = (p * t).sum()
    return 1 - (2 * inter + 1) / (p.sum() + t.sum() + 1)


def auroc(scores, labels):
    scores = np.asarray(scores); labels = np.asarray(labels).astype(bool)
    npos, nneg = labels.sum(), (~labels).sum()
    if npos == 0 or nneg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores)); ranks[order] = np.arange(1, len(scores) + 1)
    # average ties
    s_sorted = scores[order]
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j + 2) / 2
        i = j + 1
    return float((ranks[labels].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def average_precision(scores, labels):
    scores = np.asarray(scores); labels = np.asarray(labels).astype(bool)
    if labels.sum() == 0:
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    l = labels[order]
    tp = np.cumsum(l); prec = tp / np.arange(1, len(l) + 1)
    return float((prec * l).sum() / l.sum())


class HistMeter:
    """Streaming score histogram: fixed bins over [0, 1]; never stores per-voxel arrays."""

    def __init__(self, n_bins: int = 65536):
        self.n = n_bins
        self.pos = np.zeros(n_bins, np.int64)
        self.neg = np.zeros(n_bins, np.int64)
        self.count = 0
        self.s = 0.0
        self.ss = 0.0

    def add(self, scores, labels):
        scores = np.asarray(scores, np.float64).ravel()
        labels = np.asarray(labels).ravel().astype(bool)
        if scores.size == 0:
            return
        idx = np.clip((scores * self.n).astype(np.int64), 0, self.n - 1)
        self.pos += np.bincount(idx[labels], minlength=self.n)
        self.neg += np.bincount(idx[~labels], minlength=self.n)
        self.count += scores.size
        self.s += float(scores.sum())
        self.ss += float((scores * scores).sum())

    def _desc(self):
        return self.pos[::-1].astype(np.float64), self.neg[::-1].astype(np.float64)

    def auroc(self):
        p, n = self._desc()
        npos, nneg = p.sum(), n.sum()
        if npos == 0 or nneg == 0:
            return float("nan")
        neg_below = nneg - np.cumsum(n)  # negatives in strictly lower bins
        return float((p * neg_below + 0.5 * p * n).sum() / (npos * nneg))

    def ap(self):
        """Average precision, sklearn convention: sum over thresholds of (dRecall) * precision, ties grouped per bin."""
        p, n = self._desc()
        npos = p.sum()
        if npos == 0:
            return float("nan")
        tp = np.cumsum(p)
        fp = np.cumsum(n)
        prec = tp / np.maximum(tp + fp, 1)
        rec = tp / npos
        drec = np.diff(np.concatenate([[0.0], rec]))
        return float((drec * prec).sum())

    def std(self):
        if self.count == 0:
            return float("nan")
        m = self.s / self.count
        return float(max(0.0, self.ss / self.count - m * m) ** 0.5)


@torch.no_grad()
def evaluate(model, items, spacing_mode, max_cubes=None):
    model.eval()
    ink_m = HistMeter()
    surf_m = HistMeter()
    per_scroll = {}
    use = items if max_cubes is None else items[:max_cubes]
    ink_pos = 0
    for it in use:
        ct, sup, ink, um = get_cube(it)
        x = torch.from_numpy(ct.astype(np.float32) / 255.0)[None].cuda()
        sp = torch.tensor([um / 2.4 if spacing_mode == "voxel_ratio" else 1.0], device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            li, ls = model(x, sp)
        pi = torch.sigmoid(li.float())[0].cpu().numpy(); ps = torch.sigmoid(ls.float())[0].cpu().numpy()
        m = sup > 0
        ink_m.add(pi[m], ink[m] > 0)
        ink_pos += int((ink[m] > 0).sum())
        st, sm = surface_targets(sup, 6)
        surf_m.add(ps[sm], st[sm] > 0)
        per_scroll.setdefault(it["scroll"], HistMeter())
        per_scroll[it["scroll"]].add(pi[m], ink[m] > 0)
    n_sup = ink_m.count
    out = dict(cubes=len(use), sup_voxels=int(n_sup), ink_voxels=int(ink_pos),
               ink_auroc=round(ink_m.auroc(), 4), ink_ap=round(ink_m.ap(), 4),
               ink_base_rate=round(ink_pos / max(1, n_sup), 4),
               surface_auroc=round(surf_m.auroc(), 4),
               ink_score_std=round(ink_m.std(), 4))
    out["per_scroll_ink_auroc"] = {k: round(v.auroc(), 4) for k, v in per_scroll.items()}
    model.train()
    return out


@torch.no_grad()
def save_png(model, item, spacing_mode, path):
    ct, sup, ink, um = get_cube(item)
    x = torch.from_numpy(ct.astype(np.float32) / 255.0)[None].cuda()
    sp = torch.tensor([um / 2.4 if spacing_mode == "voxel_ratio" else 1.0], device="cuda")
    model.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        li, ls = model(x, sp)
    pi = torch.sigmoid(li.float())[0].cpu().numpy(); ps = torch.sigmoid(ls.float())[0].cpu().numpy()
    # choose the z slice with most supervised voxels
    z = int(np.argmax(sup.reshape(128, -1).sum(1)))
    panels = [("CT", ct[z], None), ("label sup", sup[z] * 255, None), ("label ink", ink[z] * 255, None),
              ("pred surface", (ps[z] * 255).astype(np.uint8), None), ("pred ink", (pi[z] * 255).astype(np.uint8), None)]
    W = Image.new("RGB", (128 * len(panels), 128 + 14), (0, 0, 0))
    dr = ImageDraw.Draw(W)
    for i, (name, arr, _) in enumerate(panels):
        W.paste(Image.fromarray(arr.astype(np.uint8)).convert("RGB"), (128 * i, 14))
        dr.text((128 * i + 2, 1), name, fill=(255, 255, 0))
    dr.text((2, 130 - 0), "", fill=(255, 255, 0))
    W = W.resize((W.width * 2, W.height * 2), Image.NEAREST)
    W.save(path)
    model.train()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "train9um"))
    ap.add_argument("--run", required=True)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--init", default=str(ROOT / "data" / "models" / "stos-25.57m-linear-fs4.pt"))
    ap.add_argument("--spacing-mode", choices=("one", "voxel_ratio"), default="one")
    ap.add_argument("--neg-dist", type=float, default=6.0)
    ap.add_argument("--surface-weight", type=float, default=0.5)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--feed-every", type=int, default=0, help="steps between plain-English dashboard updates (0 = every eval)")
    # run2 additions (all defaults reproduce the run1 behaviour exactly)
    ap.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True,
                    help="random 3D flips + H-W 90-degree rotations on training cubes (default on: run1 trained with this; --no-augment turns it off)")
    ap.add_argument("--intensity-jitter", type=float, default=0.0,
                    help="light CT brightness/contrast jitter amount during training only, e.g. 0.1 (0 = off)")
    ap.add_argument("--workers", type=int, default=0,
                    help="0 = load batches inline (run1 behaviour); >=1 = one background prefetch thread (never child processes)")
    ap.add_argument("--prefetch-depth", type=int, default=2, help="batches kept ready ahead by the prefetch thread")
    ap.add_argument("--grad-accum", type=int, default=1, help="micro-batches per optimizer step (effective batch = batch x grad-accum)")
    ap.add_argument("--backbone-lr-mult", type=float, default=1.0, help="learning-rate multiplier for the pretrained backbone (1.0 = same as heads)")
    ap.add_argument("--max-hours", type=float, default=0.0, help="optional wall-clock cap; stops cleanly at the next eval after this many hours (0 = off)")
    # run3 additions (all defaults reproduce the run2 behaviour exactly)
    ap.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay (run2 used 1e-4)")
    ap.add_argument("--dropout", type=float, default=0.0, help="Dropout3d probability on the decoder feature field during training (0 = off)")
    ap.add_argument("--hardneg-weight", type=float, default=0.0, help="run12: weight of hard-negative mining loss on blank/non-ink voxels (0 = off)")
    ap.add_argument("--hardneg-frac", type=float, default=0.1, help="run12: fraction of hardest non-ink voxels used by the hard-negative loss")
    ap.add_argument("--label-smoothing", type=float, default=0.0, help="label smoothing for the ink BCE loss only (0 = off)")
    ap.add_argument("--ema-decay", type=float, default=0.0,
                    help="EMA of weights with decay d, ramped as min(d, (1+step)/(10+step)); EMA is evaluated at every check (0 = off)")
    ap.add_argument("--aug-noise", type=float, default=0.0, help="std of mild Gaussian noise added to the CT (50%% chance per cube; 0 = off)")
    ap.add_argument("--aug-gamma", type=float, default=0.0, help="gamma shift strength g: gamma = exp(U(-g, g)), 50%% chance per cube (0 = off)")
    ap.add_argument("--aug-cutout", type=float, default=0.0, help="probability per cube of 3D cutout (1-2 boxes filled with the cube mean; 0 = off)")
    ap.add_argument("--aug-cutout-size", type=int, nargs=2, default=(8, 32), help="min max side length (voxels) of cutout boxes")
    ap.add_argument("--aug-blur", type=float, default=0.0, help="probability per cube of light Gaussian blur (0 = off)")
    ap.add_argument("--aug-blur-sigma", type=float, default=0.8, help="sigma of the light blur")
    ap.add_argument("--balanced-scrolls", action="store_true",
                    help="sample training cubes so each training scroll is drawn equally often (inverse frequency)")
    # run7 addition (defaults reproduce the run6 behaviour exactly)
    ap.add_argument("--soup-every", type=int, default=0,
                    help="run7: keep a running average (weight soup) of the training weights, taking one snapshot every N "
                         "steps once step >= --soup-start; the soup is scored on the check cubes at every check and saved "
                         "as best if it wins (0 = off)")
    ap.add_argument("--soup-start", type=int, default=2000, help="run7: first step at which soup snapshots are taken")
    ap.add_argument("--dinovol-ckpt", default="",
                    help="optional frozen DINOVOL v2 teacher backbone .pt to fuse with stos features (run9)")
    ap.add_argument("--dino-tile-batch", type=int, default=8,
                    help="number of 64^3 DINOVOL tiles per forward chunk (default 8)")
    # run11 addition (default reproduces the run9/run10 behaviour exactly)
    ap.add_argument("--dino-mid-layers", default="",
                    help="run11: comma-separated 0-based DINOVOL block indices (e.g. 5,11,17) whose features are fused "
                         "through a zero-initialized multi-scale adapter in addition to the last-layer features (empty = off)")
    # run13 addition (default reproduces the run11 behaviour exactly)
    ap.add_argument("--dino-lora-blocks", default="",
                    help="run13: comma-separated 0-based DINOVOL block indices (e.g. 18,19,20,21,22,23) that get trainable "
                         "LoRA adapters on attention qkv and proj; the backbone itself stays frozen (empty = off)")
    ap.add_argument("--dino-lora-rank", type=int, default=8, help="run13: LoRA rank")
    ap.add_argument("--dino-lora-alpha", type=float, default=8.0, help="run13: LoRA alpha (scale = alpha / rank)")
    ap.add_argument("--dino-lora-lr-mult", type=float, default=1.0, help="run13: learning-rate multiplier for the LoRA adapters")
    ap.add_argument("--init-weights", default="",
                    help="optional trained checkpoint (e.g. checkpoints/run2_best.pt) to start from instead of the pretrained stos encoder")
    # run20 addition (defaults reproduce the run19 behaviour exactly)
    ap.add_argument("--pseudo-dir", default="",
                    help="run20: folder of <cube>.npz sidecars (coords uint8 local zyx of unlabeled mesh-surface voxels) "
                         "for TRAIN cubes; enables EMA-teacher pseudo-label loss on those voxels (empty = off)")
    ap.add_argument("--pseudo-weight", type=float, default=0.2, help="run20: weight of the pseudo-label BCE (used only with --pseudo-dir)")
    ap.add_argument("--pseudo-conf", type=float, default=0.7,
                    help="run20: teacher confidence threshold; only unlabeled voxels with teacher ink prob >= conf or <= 1-conf are used")
    ap.add_argument("--pseudo-start", type=int, default=500, help="run20: step at which the pseudo-label loss starts")
    ap.add_argument("--pseudo-ramp", type=int, default=500, help="run20: steps over which the pseudo weight ramps linearly from 0 to full")
    a = ap.parse_args()
    run = Path(a.run); run.mkdir(parents=True, exist_ok=True)
    run_name = run.name
    logs_dir = ROOT / "logs"; logs_dir.mkdir(exist_ok=True)
    ckpt_dir = ROOT / "checkpoints"; ckpt_dir.mkdir(exist_ok=True)
    jsonl = open(logs_dir / f"{run_name}_metrics.jsonl", "a")

    def jlog(obj):
        jsonl.write(json.dumps(obj) + "\n"); jsonl.flush()
    rng = np.random.default_rng(a.seed); torch.manual_seed(a.seed)
    data = Path(a.data)
    train_items = load_split(data, "train"); val_items = load_split(data, "val")
    train_keys = {(i["scroll"], tuple(i["origin_zyx"])) for i in train_items}
    n_val_before = len(val_items)
    val_items = [i for i in val_items if (i["scroll"], tuple(i["origin_zyx"])) not in train_keys]
    print(f"val cubes {n_val_before} -> {len(val_items)} after dropping cubes whose CT cube is also in train", flush=True)
    audit = audit_manifest([dict(scroll=i["scroll"], origin_zyx=i["origin_zyx"], file=i["name"]) for i in train_items + val_items])
    print("reserved audit", audit, "train cubes", len(train_items), "val cubes", len(val_items), flush=True)
    sample_probs = None
    scroll_counts = {}
    for i in train_items:
        scroll_counts[i["scroll"]] = scroll_counts.get(i["scroll"], 0) + 1
    if a.balanced_scrolls:
        n_scr = len(scroll_counts)
        sample_probs = np.array([1.0 / (n_scr * scroll_counts[i["scroll"]]) for i in train_items], dtype=np.float64)
        sample_probs /= sample_probs.sum()
    print("train cubes per scroll", scroll_counts, "balanced_scrolls", bool(a.balanced_scrolls), flush=True)
    global PSEUDO
    if a.pseudo_dir:
        pc, pinfo = load_pseudo(a.pseudo_dir, train_items)
        PSEUDO = dict(coords=pc)
        print(f"run20 pseudo-labels enabled: dir {a.pseudo_dir}, {pinfo}, weight {a.pseudo_weight}, conf {a.pseudo_conf}, "
              f"start {a.pseudo_start}, ramp {a.pseudo_ramp}, teacher = EMA weights", flush=True)
    extra_aug = dict(noise=a.aug_noise, gamma=a.aug_gamma, cutout=a.aug_cutout, cutout_size=tuple(a.aug_cutout_size),
                     blur=a.aug_blur, blur_sigma=a.aug_blur_sigma)
    if not any(extra_aug[k] > 0 for k in ("noise", "gamma", "cutout", "blur")):
        extra_aug = None
    accum = max(1, a.grad_accum)
    eff_batch = a.batch * accum
    steps_per_epoch = max(1, len(train_items) // eff_batch)
    feed_every = a.feed_every or a.eval_every
    tr_scrolls = sorted({i["scroll"] for i in train_items}); va_scrolls = sorted({i["scroll"] for i in val_items})
    mid_layers = tuple(int(s) for s in a.dino_mid_layers.split(",") if s.strip())
    if mid_layers and not a.dinovol_ckpt:
        raise SystemExit("--dino-mid-layers needs --dinovol-ckpt")
    lora_blocks = tuple(int(s) for s in a.dino_lora_blocks.split(",") if s.strip())
    if lora_blocks and not a.dinovol_ckpt:
        raise SystemExit("--dino-lora-blocks needs --dinovol-ckpt")
    model = InkSurfaceNet.from_stos_checkpoint(
        a.init, field_stride=4, dinovol_ckpt=(a.dinovol_ckpt or None), dino_tile_batch=a.dino_tile_batch,
        dino_mid_layers=mid_layers,
        dino_lora_blocks=lora_blocks, dino_lora_rank=a.dino_lora_rank, dino_lora_alpha=a.dino_lora_alpha
    ).cuda()
    if mid_layers:
        n_mid = sum(p.numel() for n, p in model.named_parameters() if n.startswith("dino_mid_"))
        print(f"DINOVOL multi-scale adapter enabled: mid blocks {list(mid_layers)} (0-based), extra params {n_mid}", flush=True)
    if lora_blocks:
        n_lora = sum(p.numel() for n, p in model.named_parameters() if n.startswith("dino_lora."))
        print(f"DINOVOL LoRA enabled: blocks {list(lora_blocks)} (0-based), rank {a.dino_lora_rank}, "
              f"alpha {a.dino_lora_alpha}, lr mult {a.dino_lora_lr_mult}, LoRA params {n_lora}", flush=True)
    if a.dinovol_ckpt:
        n_adapt = sum(p.numel() for p in model.dino_adapter.parameters())
        print(f"DINOVOL frozen backbone fused: {a.dinovol_ckpt} (tile_batch={a.dino_tile_batch}, adapter_params={n_adapt})", flush=True)
    if a.init_weights:
        ck0 = torch.load(a.init_weights, map_location="cpu", weights_only=False)
        model.load_state_dict(ck0["model"], strict=True)
        print(f"starting weights loaded from {a.init_weights} (step {ck0.get('step')})", flush=True)
    else:
        print(f"starting weights: pretrained stos encoder {a.init}", flush=True)
    DecoderDropout(model, a.dropout)
    if a.dropout > 0:
        print(f"decoder Dropout3d p={a.dropout} (training only)", flush=True)
    if lora_blocks and a.dino_lora_lr_mult != 1.0:
        lo = [p for n, p in model.named_parameters() if n.startswith("dino_lora.")]
        rest = [p for n, p in model.named_parameters() if not n.startswith("dino_lora.")]
        opt = torch.optim.AdamW([dict(params=rest, lr=a.lr, lr_mult=1.0),
                                 dict(params=lo, lr=a.lr * a.dino_lora_lr_mult, lr_mult=a.dino_lora_lr_mult)],
                                lr=a.lr, weight_decay=a.weight_decay)
    elif a.backbone_lr_mult != 1.0:
        bb = [p for n, p in model.named_parameters() if n.startswith("backbone.")]
        hd = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
        opt = torch.optim.AdamW([dict(params=bb, lr=a.lr * a.backbone_lr_mult, lr_mult=a.backbone_lr_mult),
                                 dict(params=hd, lr=a.lr, lr_mult=1.0)], lr=a.lr, weight_decay=a.weight_decay)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    best_ink, best_step = float("-inf"), None
    best_path = ckpt_dir / f"{run_name}_best.pt"
    use_ema = a.ema_decay > 0
    ema = None
    if use_ema:
        ema = copy.deepcopy(model).eval()
        for p_ in ema.parameters():
            p_.requires_grad_(False)
        print(f"EMA enabled, decay {a.ema_decay} with warmup ramp min(decay, (1+step)/(10+step))", flush=True)
    best_kind, best_ema_step = "raw", None
    use_soup = a.soup_every > 0
    soup_sd, soup_n, soup_steps = None, 0, []
    soup_model = None
    if use_soup:
        soup_model = copy.deepcopy(model).eval()
        for p_ in soup_model.parameters():
            p_.requires_grad_(False)
        print(f"snapshot soup enabled: average of raw training weights snapshotted every {a.soup_every} steps "
              f"from step {a.soup_start}", flush=True)

    @torch.no_grad()
    def soup_add():
        """Add the current raw weights to the running soup average (kept on CPU, float32 accumulation)."""
        nonlocal soup_sd, soup_n
        msd = model.state_dict()
        if soup_sd is None:
            soup_sd = {k: (v.detach().float().cpu().clone() if v.dtype.is_floating_point else v.detach().cpu().clone())
                       for k, v in msd.items()}
        else:
            for k, v in soup_sd.items():
                if v.dtype.is_floating_point:
                    v.add_(msd[k].detach().float().cpu())
        soup_n += 1

    @torch.no_grad()
    def soup_load():
        sd = {}
        for k, v in soup_model.state_dict().items():
            sd[k] = (soup_sd[k] / soup_n).to(v.dtype) if v.dtype.is_floating_point else soup_sd[k]
        soup_model.load_state_dict(sd, strict=True)

    def cpu_sd(m):
        return {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}

    def maybe_save_best(e, e_ema=None):
        """Save checkpoints/<run>_best.pt when raw (or EMA) val Ink AUROC beats the best so far.
        The 'model' key always holds the winning weights in the run2_best.pt format, so eval_3d_val_fast.py loads it unchanged."""
        nonlocal best_ink, best_step, best_kind, best_ema_step
        cands = [("raw", e["ink_auroc"], model)]
        if e_ema is not None:
            cands.append(("ema", e_ema["ink_auroc"], ema))
        kind, v, src_m = max(cands, key=lambda c: c[1] if c[1] == c[1] else float("-inf"))
        if v == v and v > best_ink:  # v == v rejects NaN
            prev = best_ink
            best_ink, best_step, best_kind = v, e["step"], kind
            payload = dict(model=cpu_sd(src_m), step=e["step"], ink_auroc=v, args=vars(a))
            if use_ema:
                payload.update(best_kind=kind, raw_model=cpu_sd(model), ema_model=cpu_sd(ema),
                               raw_ink_auroc=e["ink_auroc"], ema_ink_auroc=e_ema["ink_auroc"])
            torch.save(payload, best_path)
            print(f"NEW BEST ink_auroc {v} ({kind}) at step {e['step']} (previous best {prev if prev > float('-inf') else 'none'}) -> saved {best_path.name}", flush=True)
            jlog(dict(type="best", step=e["step"], ink_auroc=v, kind=kind))
            return True
        return False
    metrics = open(logs_dir / f"{run_name}_metrics.csv", "w", newline="")
    mw = csv.writer(metrics); mw.writerow(["step", "loss", "ink_loss", "surface_loss", "lr", "s_per_step", "peak_vram_MiB"])
    evals = []
    e0 = evaluate(model, val_items, a.spacing_mode)
    e0["step"] = 0; evals.append(e0); print("eval", json.dumps(e0), flush=True); jlog(dict(type="eval", **e0))
    e0_ema = None
    if use_ema:
        e0_ema = evaluate(ema, val_items, a.spacing_mode); e0_ema["step"] = 0
    maybe_save_best(e0, e0_ema)
    aug_words = ("with random 3D flips and turns" if a.augment else "without flipping or turning the cubes")
    if a.augment and a.intensity_jitter > 0:
        aug_words += f" and slight brightness changes (up to {int(round(a.intensity_jitter * 100))}%)"
    batch_words = f"{a.batch} cubes at a time" if accum == 1 else f"{a.batch} cubes at a time, {accum} groups per step ({eff_batch} cubes per step)"
    feed("training", f"Training started ({run_name})",
         f"The 3D ink model started learning on the RTX 5050. It trains on {len(train_items)} cubes from {len(tr_scrolls)} scrolls "
         f"({', '.join(tr_scrolls)}) and is checked on {len(val_items)} held-back cubes ({', '.join(va_scrolls)}). "
         f"Reserved-scroll check: {audit['violations']} problems found, so none of the 13 judging scrolls are used. "
         f"Plan: {a.steps} steps, about {a.steps / steps_per_epoch:.1f} passes through the training set, {batch_words}, {aug_words}. "
         f"It is checked every {a.eval_every} steps, and the best version so far is always kept. "
         f"Before any training, the starting model's ink score on the check cubes is {e0['ink_auroc']} "
         f"(0.5 means guessing, 1.0 means perfect) and its surface score is {e0['surface_auroc']}.")
    prefetch = None
    if a.workers >= 1:
        prefetch = ThreadPrefetcher(train_items, len(train_items), a.batch, rng, a.seed, a.neg_dist,
                                    a.augment, a.intensity_jitter, depth=a.prefetch_depth, probs=sample_probs, extra=extra_aug)
        print(f"prefetch: 1 background thread, depth {a.prefetch_depth}", flush=True)
    t_run0 = time.time()
    stopped_early = False
    first_losses = []
    save_png(model, val_items[len(val_items) // 2], a.spacing_mode, logs_dir / f"{run_name}_val_step0000.png")
    torch.cuda.reset_peak_memory_stats()
    model.train()
    t_prev = time.time()
    pseudo_stats = [0.0, 0.0, 0.0, 0]  # unlabeled voxels seen, confident, confident-ink, batches
    for step in range(1, a.steps + 1):
        lr = a.lr * min(1.0, step / a.warmup) * 0.5 * (1 + math.cos(math.pi * step / a.steps))
        for g in opt.param_groups:
            g["lr"] = lr * g.get("lr_mult", 1.0)
        opt.zero_grad(set_to_none=True)
        for micro in range(accum):
            if prefetch is not None and accum == 1:
                bt = prefetch.next()
            else:
                idx = draw_indices(rng, len(train_items), a.batch, sample_probs)
                bt = batch_tensors(train_items, idx, rng, a.neg_dist, True, a.augment, a.intensity_jitter, extra_aug)
            x, sup, ink, st, sm, um = bt[:6]
            uns = bt[6] if len(bt) > 6 else None
            sp = um if a.spacing_mode == "voxel_ratio" else torch.ones_like(um)
            t_p_pre = None
            if PSEUDO is not None and use_ema and uns is not None:
                # teacher forward BEFORE the student forward: the shared DINOVOL backbone is gradient-checkpointed,
                # so running it between the student forward and backward breaks recomputation
                with torch.no_grad():
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        t_li, _ = ema(x, sp)
                    t_p_pre = torch.sigmoid(t_li.float())
            with torch.autocast("cuda", dtype=torch.bfloat16):
                li, ls = model(x, sp)
            li_loss = masked_bce(li, ink, sup > 0, smoothing=a.label_smoothing) + dice_loss(li, ink, (sup > 0).float())
            if a.hardneg_weight > 0:
                li_loss = li_loss + a.hardneg_weight * hardneg_loss(li, ink, sup, a.hardneg_frac)
            ls_loss = masked_bce(ls, st, sm)
            loss = li_loss + a.surface_weight * ls_loss
            p_loss = None
            if PSEUDO is not None and use_ema and uns is not None:
                t_p = t_p_pre
                conf = (uns > 0) & ((t_p >= a.pseudo_conf) | (t_p <= 1.0 - a.pseudo_conf))
                bce_p = F.binary_cross_entropy_with_logits(li.float(), t_p, reduction="none")
                cf = conf.float()
                p_loss = (bce_p * cf).sum() / cf.sum().clamp(min=1.0)
                if step > a.pseudo_start:
                    ramp = min(1.0, (step - a.pseudo_start) / max(1, a.pseudo_ramp))
                    loss = loss + a.pseudo_weight * ramp * p_loss
                pseudo_stats[0] += float((uns > 0).float().sum())
                pseudo_stats[1] += float(cf.sum())
                pseudo_stats[2] += float(((uns > 0) & (t_p >= a.pseudo_conf)).float().sum())
                pseudo_stats[3] += 1
            (loss / accum).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if use_ema:
            d_ema = min(a.ema_decay, (1.0 + step) / (10.0 + step))
            ema_update(ema, model, d_ema)
        if use_soup and step >= a.soup_start and step % a.soup_every == 0:
            soup_add(); soup_steps.append(step)
        if step % 10 == 0 or step == 1:
            if not math.isfinite(loss.item()):
                raise RuntimeError(f"non-finite loss at step {step}: {loss.item()}")
            torch.cuda.synchronize()
            dt = (time.time() - t_prev) / (10 if step > 1 else 1); t_prev = time.time()
            row = [step, round(loss.item(), 4), round(li_loss.item(), 4), round(ls_loss.item(), 4), round(lr, 6), round(dt, 3),
                   round(torch.cuda.max_memory_allocated() / 2**20)]
            first_losses.append(row[1])
            mw.writerow(row); metrics.flush(); jlog(dict(type="train", step=row[0], loss=row[1], ink_loss=row[2], surface_loss=row[3], lr=row[4], s_per_step=row[5], peak_vram_MiB=row[6]))
            print("step", row, flush=True)
            if PSEUDO is not None and pseudo_stats[3] > 0:
                nb = pseudo_stats[3]
                pmsg = dict(type="pseudo", step=step, unsup_vox_per_batch=round(pseudo_stats[0] / nb, 1),
                            confident_frac=round(pseudo_stats[1] / max(1.0, pseudo_stats[0]), 4),
                            confident_ink_frac=round(pseudo_stats[2] / max(1.0, pseudo_stats[1]), 4),
                            pseudo_loss=round(float(p_loss.item()), 4) if p_loss is not None else None,
                            active=bool(step > a.pseudo_start))
                print("pseudo", json.dumps(pmsg), flush=True); jlog(pmsg)
                pseudo_stats[:] = [0.0, 0.0, 0.0, 0]
        if step % a.eval_every == 0 or step == a.steps:
            e = evaluate(model, val_items, a.spacing_mode); e["step"] = step
            e_ema = None
            if use_ema:
                e_ema = evaluate(ema, val_items, a.spacing_mode); e_ema["step"] = step
                e["raw_ink_auroc"] = e["ink_auroc"]
                e["ema"] = {k: v for k, v in e_ema.items() if k != "step"}
                # headline scores = whichever of raw / EMA is better at this check (the candidate saved as best)
                if e_ema["ink_auroc"] > e["ink_auroc"]:
                    for k in ("ink_auroc", "ink_ap", "surface_auroc", "ink_score_std", "per_scroll_ink_auroc"):
                        e[k] = e_ema[k]
                    e["eval_kind"] = "ema"
                else:
                    e["eval_kind"] = "raw"
                print("eval_ema", json.dumps(e_ema), flush=True)
            evals.append(e); jlog(dict(type="eval", **e))
            print("eval", json.dumps(e), flush=True)
            png_model = ema if (use_ema and e.get("eval_kind") == "ema") else model
            save_png(png_model, val_items[len(val_items) // 2], a.spacing_mode, logs_dir / f"{run_name}_val_step{step:04d}.png")
            last_payload = dict(model=model.state_dict(), step=step, args=vars(a))
            if use_ema:
                last_payload["ema_model"] = ema.state_dict()
            torch.save(last_payload, ckpt_dir / f"{run_name}_last.pt")
            is_best = maybe_save_best(e if not use_ema else dict(e, ink_auroc=e["raw_ink_auroc"]), e_ema)
            if use_soup and soup_n > 0:
                soup_load()
                e_soup = evaluate(soup_model, val_items, a.spacing_mode); e_soup["step"] = step
                e_soup["soup_snapshots"] = soup_n
                e_soup["soup_steps"] = [soup_steps[0], soup_steps[-1]]
                print("eval_soup", json.dumps(e_soup), flush=True)
                jlog(dict(type="eval_soup", **e_soup))
                if e_soup["ink_auroc"] == e_soup["ink_auroc"] and e_soup["ink_auroc"] > best_ink:
                    prev = best_ink
                    best_ink, best_step, best_kind = e_soup["ink_auroc"], step, "soup"
                    payload = dict(model=cpu_sd(soup_model), step=step, ink_auroc=best_ink, args=vars(a),
                                   best_kind="soup", raw_model=cpu_sd(model), soup_snapshots=soup_n,
                                   soup_steps=list(soup_steps), raw_ink_auroc=e.get("raw_ink_auroc", e["ink_auroc"]))
                    if use_ema:
                        payload.update(ema_model=cpu_sd(ema), ema_ink_auroc=e_ema["ink_auroc"])
                    torch.save(payload, best_path)
                    print(f"NEW BEST ink_auroc {best_ink} (soup of {soup_n} snapshots) at step {step} (previous best {prev}) -> saved {best_path.name}", flush=True)
                    jlog(dict(type="best", step=step, ink_auroc=best_ink, kind="soup"))
                    is_best = True
                model.train()
            recent = first_losses[-10:]
            avg_recent = sum(recent) / max(1, len(recent))
            avg_start = sum(first_losses[:5]) / max(1, len(first_losses[:5]))
            trend = "going down" if avg_recent < avg_start else "not going down yet"
            di = e["ink_auroc"] - e0["ink_auroc"]; ds = e["surface_auroc"] - e0["surface_auroc"]
            word = lambda d: "better" if d > 0.005 else ("worse" if d < -0.005 else "about the same")
            feed("training", f"Training update: step {step} of {a.steps} (pass {step / steps_per_epoch:.1f})",
                 f"Ink score on the check cubes: {e['ink_auroc']} ({word(di)} than the start, {e0['ink_auroc']}). "
                 f"Surface score: {e['surface_auroc']} ({word(ds)} than the start, {e0['surface_auroc']}). "
                 f"Training error is {trend}: started near {avg_start:.3f}, now near {avg_recent:.3f}. "
                 f"Speed about {row[5]} s per step, peak graphics memory {row[6]} MB. "
                 + (f"This is the best ink score so far, so this version was saved as the best."
                    if is_best else f"Best ink score so far: {best_ink} at step {best_step}.")
                 + " Latest checkpoint saved.")
            if a.max_hours > 0 and step < a.steps and (time.time() - t_run0) > a.max_hours * 3600:
                stopped_early = True
                print(f"max-hours {a.max_hours} reached at step {step}; stopping cleanly", flush=True)
                break
    if prefetch is not None:
        prefetch.close()
    metrics.close()
    best = max(evals, key=lambda x: x["ink_auroc"])
    last_step = evals[-1]["step"]
    feed("training", f"Training run {'stopped early' if stopped_early else 'finished'} ({run_name})",
         f"{'Stopped' if stopped_early else 'Finished'} {last_step} of {a.steps} steps. Best ink score on the check cubes: {best['ink_auroc']} at step {best['step']} "
         f"(start was {e0['ink_auroc']}). Final surface score: {evals[-1]['surface_auroc']}. The best version and the latest version are saved in the checkpoints folder.")
    (logs_dir / f"{run_name}_evals.json").write_text(json.dumps(dict(evals=evals, reserved_audit=audit, train_cubes=len(train_items),
                                                   val_cubes=len(val_items), best_ink_auroc=best_ink, best_step=best_step,
                                                   stopped_early=stopped_early, args=vars(a)), indent=1))


if __name__ == "__main__":
    main()
