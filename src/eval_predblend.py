"""Prediction-level averaging (mean of per-voxel probabilities) of several 9 um ink checkpoints.

Same 528 held-out val cubes, reserved audit, histograms and metrics as src/eval_3d_val_fast.py.
Models are loaded once on the CPU and moved to the GPU one at a time, so only one model is on the
GPU at once (fits easily in 8 GB). Each model's plain / tta4 predictions are also scored on their own.
Usage: python src/eval_predblend.py --ckpts checkpoints/a.pt checkpoints/b.pt --out outputs/eval3d_predblend_x
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import train_ink9 as T  # noqa: E402
import eval_3d_val as E  # noqa: E402
import eval_3d_val_fast as F  # noqa: E402
from reserved_guard import audit_manifest  # noqa: E402

# --- run13/run17/run19 use different LoRA block sets, but the DINOVOL backbone is a shared cached object that
# refuses a second, different LoRA block set. Allow the union of hooked blocks; a hook adds nothing when the
# active model's LoRA bank has no adapter for that block (each bank only holds its own blocks).
import model_ink9 as MI  # noqa: E402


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--data", default=str(ROOT / "data" / "train9um"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=4)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    val, local, n_val_raw = E.load_val(Path(a.data))
    audit = audit_manifest([dict(scroll=i["scroll"], origin_zyx=i["origin_zyx"], file=i["name"]) for i in val])
    print(f"val cubes {n_val_raw} -> {len(val)} after dedupe vs train; reserved audit {audit}", flush=True)

    names = [Path(c).stem for c in a.ckpts]
    models, metas = [], []
    for c in a.ckpts:
        m, meta = E.load_model(Path(c))
        m = m.cpu()
        models.append(m); metas.append(meta)
        print("checkpoint", c, "step", meta.get("step"), "ink_auroc", meta.get("ink_auroc"), "kind", meta.get("best_kind"), flush=True)
    torch.cuda.empty_cache()

    members = names + ["blend"]
    scrolls = sorted({i["scroll"] for i in val})
    hist = {k: {mo: {g: dict(ink=F.H(), surf=F.HLog()) for g in ["all"] + scrolls} for mo in F.MODES} for k in members}
    within = {k: {mo: {g: [0.0, 0] for g in ["all"] + scrolls} for mo in F.MODES} for k in members}
    top = {s: [] for s in scrolls}
    timing = {mo: 0.0 for mo in F.MODES}
    t_load = 0.0

    for b0 in range(0, len(val), a.batch):
        tl = time.time()
        cubes = []
        for it in val[b0:b0 + a.batch]:
            ct, sup, ink, um = T.get_cube(it)
            st, sm = T.surface_targets(sup, 6.0)
            cubes.append(dict(it=it, scroll=it["scroll"], ct=ct, sup=sup > 0, ink=ink > 0, st=st > 0, sm=sm))
        t_load += time.time() - tl
        cts = [c["ct"] for c in cubes]
        for mode, n_tta in F.MODES.items():
            t0 = time.time()
            per = {}
            for nm, m in zip(names, models):
                m.cuda()
                pi_l, ps_l = E.predict_batch(m, cts, n_tta, len(cts))
                torch.cuda.synchronize()
                m.cpu()
                per[nm] = ([p.astype(np.float32) for p in pi_l], [p.astype(np.float32) for p in ps_l])
            per["blend"] = ([np.mean([per[nm][0][j] for nm in names], axis=0) for j in range(len(cubes))],
                            [np.mean([per[nm][1][j] for nm in names], axis=0) for j in range(len(cubes))])
            timing[mode] += time.time() - t0
            for k in members:
                for j, c in enumerate(cubes):
                    pi, ps = per[k][0][j], per[k][1][j]
                    if k == "blend":
                        c[mode] = pi
                    mm = c["sup"]; yi = c["ink"][mm]
                    for g in ("all", c["scroll"]):
                        hist[k][mode][g]["ink"].add(pi[mm], yi)
                        hist[k][mode][g]["surf"].add(ps[c["sm"]], c["st"][c["sm"]])
                    if yi.any() and not yi.all():
                        au = T.auroc(pi[mm].astype(np.float64), yi)
                        for g in ("all", c["scroll"]):
                            within[k][mode][g][0] += float(au); within[k][mode][g][1] += 1
        for c in cubes:
            n_ink = int(c["ink"][c["sup"]].sum())
            lst = top[c["scroll"]]
            lst.append((n_ink, c["it"]["name"], c))
            lst.sort(key=lambda x: (-x[0], x[1]))
            del lst[2:]
        if b0 % (a.batch * 25) == 0:
            print(f"  {b0 + len(cubes)}/{len(val)} cubes, {time.time() - t_all:.0f}s", flush=True)

    results = dict(method="prediction-level average: mean of per-voxel probabilities across checkpoints (ink and surface heads)",
                   checkpoints=list(a.ckpts), checkpoint_steps=[mt.get("step") for mt in metas],
                   val_cubes=len(val), val_cubes_before_dedupe=n_val_raw, reserved_audit=audit,
                   per_scroll_cube_counts={s: sum(1 for i in val if i["scroll"] == s) for s in scrolls},
                   members={})
    for k in members:
        results["members"][k] = {}
        for mode in F.MODES:
            mr = dict(tta=F.MODES[mode], groups={})
            for g in ["all"] + scrolls:
                ink = F.metrics(hist[k][mode][g]["ink"])
                surf = F.metrics(hist[k][mode][g]["surf"])
                w = within[k][mode][g]
                mr["groups"][g] = dict(ink=ink, surface_auroc=surf["auroc"], surface=surf,
                                       ink_auroc_within_cube_mean=round(w[0] / w[1], 4) if w[1] else None,
                                       within_cube_count=w[1])
            results["members"][k][mode] = mr
            print(k, mode, json.dumps({g: dict(ink_auroc=v["ink"]["auroc"], ink_ap=v["ink"]["ap"], dice=v["ink"]["best_dice"],
                                               surf=v["surface_auroc"]) for g, v in mr["groups"].items()}), flush=True)
    results["modes"] = results["members"]["blend"]  # same layout as eval_3d_val_fast summaries

    rows, chosen = [], []
    for s in scrolls:
        for n_ink, name, c in top[s][:2]:
            sup_p = c["sup"].max(0)
            ct_p = F.proj(c["ct"], c["sup"])
            panels = [("CT at surface", np.where(sup_p, ct_p, 40).astype(np.uint8)),
                      ("ink ground truth", np.where(c["ink"].max(0), 255, np.where(sup_p, 70, 20)).astype(np.uint8))]
            for mode in F.MODES:
                pm = F.proj(c[mode], c["sup"])
                panels.append((f"blend pred ink {mode}", np.where(sup_p, np.clip(pm * 255, 0, 255), 0).astype(np.uint8)))
            rows.append((f"{s} {name} (ink vox {n_ink})", panels))
            chosen.append(dict(scroll=s, cube=name, ink_voxels_supervised=n_ink))
    png = out / "preview_ink_maps.png"
    E.preview(png, rows[:4])
    results["preview"] = dict(png=str(png), cubes=chosen[:4],
                              columns=["CT at surface", "ink ground truth", "blend pred ink plain", "blend pred ink tta4"])
    results["timing"] = dict(cube_load_seconds=round(t_load, 1), inference_seconds={k: round(v, 1) for k, v in timing.items()},
                             total_seconds=round(time.time() - t_all, 1),
                             peak_gpu_mb=round(torch.cuda.max_memory_allocated() / 2**20))
    js = out / "summary.json"
    js.write_text(json.dumps(results, indent=1))
    print("saved", js, png, json.dumps(results["timing"]), flush=True)
    print("done", round(time.time() - t_all, 1), "s", flush=True)


if __name__ == "__main__":
    main()
