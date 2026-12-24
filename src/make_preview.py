"""Preview for 4 chosen held-out cubes (2 per scroll, most ink voxels), max-projection through the cube.
Columns: CT at the labeled surface | ink ground truth | plain ink probability | tta4 ink probability.
Only labeled-surface voxels are shown; each ink map is scaled to its own 99.5th percentile.
"""
import sys, json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import eval_3d_val as E  # noqa

summary = json.loads((ROOT / "outputs" / "eval3d_run2_best" / "summary.json").read_text())
chosen = [c["cube"] for c in summary["preview"]["cubes"]]
val = {p.name: p for p in (ROOT / "data" / "train9um" / "val").glob("*.npz")}
model, meta = E.load_model(ROOT / "checkpoints" / "run2_best.pt")

def font(sz):
    for f in (r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\segoeui.ttf"):
        try:
            return ImageFont.truetype(f, sz)
        except Exception:
            pass
    return ImageFont.load_default()

def heat(p):
    p = np.clip(p, 0, 1)
    r = np.clip(p * 3, 0, 1); g = np.clip(p * 3 - 1, 0, 1); b = np.clip(p * 3 - 2, 0, 1)
    return (np.stack([r, g, b], -1) * 255).astype(np.uint8)

def proj(v, sup):
    return np.where(sup, v, -1.0).max(0)

S, PAD, HEAD, LEFT = 384, 10, 36, 220
rows = []
for name in chosen:
    d = np.load(val[name])
    ct, sup, ink = d["ct"], d["sup"] > 0, d["ink"] > 0
    pp, _ = E.predict_batch(model, [ct], 1)
    tp, _ = E.predict_batch(model, [ct], 4)
    sup_p = sup.max(0)
    ctp = proj(ct.astype(np.float32), sup)
    lo, hi = np.percentile(ctp[sup_p], 1), np.percentile(ctp[sup_p], 99.5)
    ctg = np.clip((ctp - lo) / max(hi - lo, 1), 0, 1)
    ct_rgb = (np.stack([ctg] * 3, -1) * 255).astype(np.uint8)
    ct_rgb[~sup_p] = 0
    gtp = (ink & sup).max(0)
    gt = np.zeros(sup_p.shape + (3,), np.uint8)
    gt[sup_p] = (60, 60, 60)
    gt[gtp] = (255, 255, 255)
    panels = []
    for pr in (pp[0], tp[0]):
        v = proj(pr, sup)
        hp = max(float(np.percentile(v[sup_p], 99.5)), 1e-6)
        img = heat(v / hp)
        img[~sup_p] = 0
        panels.append(img)
    rows.append((name.split("_")[0], ct_rgb, gt, panels[0], panels[1], int((ink & sup).sum())))

F1, F2 = font(22), font(18)
cols = ["CT scan at the surface", "Ink ground truth (white)", "Model ink map: plain", "Model ink map: 4x averaged"]
W = LEFT + 4 * (S + PAD) + PAD
H = HEAD + len(rows) * (S + PAD) + 40
canvas = Image.new("RGB", (W, H), (12, 12, 12))
dr = ImageDraw.Draw(canvas)
for c, t in enumerate(cols):
    dr.text((LEFT + c * (S + PAD) + 6, 7), t, fill=(255, 230, 90), font=F1)
for r, (scroll, a, b, c_, d_, n) in enumerate(rows):
    y = HEAD + r * (S + PAD)
    dr.text((10, y + S // 2 - 36), "Scroll " + scroll.replace("PHerc", ""), fill=(255, 255, 255), font=F1)
    dr.text((10, y + S // 2 - 6), "held-out cube", fill=(190, 190, 190), font=F2)
    dr.text((10, y + S // 2 + 18), f"{n} ink points", fill=(190, 190, 190), font=F2)
    for c, arr in enumerate((a, b, c_, d_)):
        canvas.paste(Image.fromarray(arr).resize((S, S), Image.LANCZOS), (LEFT + c * (S + PAD), y))
dr.text((10, H - 32), "Each panel is a view through the whole cube (brightest value along the depth). Ink maps: brighter = more likely ink; black = not a labeled surface.", fill=(170, 170, 170), font=F2)
out = ROOT / "outputs" / "eval3d_run2_best" / "preview_ink_maps.png"
canvas.save(out)
print("saved", out, canvas.size)
