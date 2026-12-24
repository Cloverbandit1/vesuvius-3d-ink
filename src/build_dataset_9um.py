"""Build native ~8-9 um 3D ink + writing-surface label cubes from organizer 20260918 ink labels.

Sources (all public, CC BY-NC 4.0 data): Vesuvius Challenge open-data S3.
For each labeled segment:
  - high-res tifxyz mesh (the grid the 2D label canvas is aligned to, via meta scale)
  - ~9 um tifxyz mesh of the same segment on the target ~8-9 um volume
  - organizer ink labels: inklabels.zarr (ink) and supervision.zarr (labeled/supervised area)
Mapping: label canvas <- high-res mesh grid / scale; high-res grid -> ~9 um grid by half-cell resample;
~9 um grid -> bilinear interpolation of the ~9 um mesh xyz; points voxelized (rounded) into 128^3 cubes.
Outputs per cube: ct uint8, sup uint8 (supervised surface voxels), ink uint8 (ink subset of sup).
Every cube passes reserved_guard.assert_allowed (no Grand Prize scroll at all).
"""
from __future__ import annotations
import argparse, json, sys, time, urllib.request, hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, tifffile, zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reserved_guard import assert_allowed  # noqa: E402

S3 = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
ASH = "https://dl.ash2txt.org/full-scrolls/Scroll4/PHerc1667.volpkg/volumes_zarr/20231117161658.zarr"

SOURCES = [
    dict(scroll="PHerc0139", vol=f"{S3}/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr", um=9.362,
         segs=[(s, f"{i}-on-20260102150214-2.399um.tifxyz", f"{i}-on-20250728140407-9.362um.tifxyz", "ink-labels/2.399um-volume-20260102150214/20260918")
               for s, i in [("20250108000005-w030_2025010818", "20250108000005"), ("20250831000000-w040_2025083102", "20250831000000"),
                            ("20260108000000-w041_2026010816", "20260108000000"), ("20260112000000-w043_2026011217", "20260112000000"),
                            ("20260115000000-w044_2026011522", "20260115000000"), ("20260126000000-w045_2026012619", "20260126000000"),
                            ("20260302000000-w039_2026030210", "20260302000000"), ("20260317000000-w035_2026031718", "20260317000000")]]),
    dict(scroll="PHerc0814", vol=f"{S3}/PHerc0814/volumes/20250804134230-9.362um-1.2m-113keV-masked.zarr", um=9.362,
         segs=[("20260226000000-46527_2um_try2", "20260226000000-on-20260309142202-2.399um.tifxyz", "20260226000000-on-20250804134230-9.362um.tifxyz", "ink-labels/2.399um-volume-20260309142202/20260918")]),
    dict(scroll="PHerc0500P2", vol=f"{S3}/PHerc0500P2/volumes/20250820143440-9.362um-1.2m-113keV-masked.zarr", um=9.362,
         segs=[("20250825181859--1", "20250825181859-on-20250526151718-2.215um.tifxyz", "20250825181859-on-20250820143440-9.362um.tifxyz", "ink-labels/2.215um-volume-20250526151718/20260918")]),
    dict(scroll="PHerc0009B", vol=f"{S3}/PHerc0009B/volumes/20250521125136-8.640um-1.2m-116keV-masked.zarr", um=8.64,
         segs=[("20250919125754-auto_grown_20250919055754487_inp_hr", "20250919125754-on-20250820154339-2.401um.tifxyz", "20250919125754-on-20250521125136-8.64um.tifxyz", "ink-labels/2.401um-volume-20250820154339/20260918")]),
    dict(scroll="PHerc1667", vol=ASH, um=7.91,
         segs=[(s, f"{i}-on-20251217075048-2.399um.tifxyz", f"{i}-on-20231117161658-7.91um.tifxyz", "ink-labels/2.399um-volume-20251217075048/20260918")
               for s, i in [("20240304141531-w013_20240304141531_flatboi", "20240304141531"), ("20240304144031-w018_20240304144031_flatboi", "20240304144031"),
                            ("20240304161941-w023_20240304161941_flatboi", "20240304161941"), ("20251208130119-w028_20251208130119156_flatboi", "20251208130119"),
                            ("20251212185248-w029_20251212185248662_flatboi", "20251212185248"), ("20251223230000-w031_2025122323_flatboi", "20251223230000")]]),
]
# Held-out evaluation scroll (non-GP): never used for training.
EVAL_SOURCES = [
    dict(scroll="PHerc0841", vol=f"{S3}/PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr", um=9.366, segs=None),
]


def dl(url: str, dest: Path, retries: int = 4) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return True
    for k in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                data = r.read()
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(data)
            tmp.replace(dest)
            return True
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                return False
            time.sleep(1 + k)
        except Exception:
            time.sleep(1 + k)
    raise RuntimeError(f"download failed {url}")


def read_mesh(d: Path):
    meta = json.loads((d / "meta.json").read_text())
    sc = meta["scale"]
    sc = float(sc[0]) if isinstance(sc, list) else float(sc)
    x, y, z = (tifffile.imread(d / f"{a}.tif").astype(np.float64) for a in "xyz")
    ok = (x >= 0) & (y >= 0) & (z >= 0) & np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    xyz = np.stack([x, y, z], -1)
    xyz[~ok] = np.nan
    return xyz, sc


def half_cell(H, W, H2, W2):
    iy, ix = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    return (iy + 0.5) * (H2 / H) - 0.5, (ix + 0.5) * (W2 / W) - 0.5


def bilinear(g, fy, fx):
    H, W = g.shape[:2]
    y0 = np.floor(fy).astype(np.int64); x0 = np.floor(fx).astype(np.int64)
    inside = (y0 >= 0) & (x0 >= 0) & (y0 + 1 < H) & (x0 + 1 < W)
    y0 = np.clip(y0, 0, H - 2); x0 = np.clip(x0, 0, W - 2)
    wy = (fy - y0)[..., None]; wx = (fx - x0)[..., None]
    out = (g[y0, x0] * (1 - wy) * (1 - wx) + g[y0 + 1, x0] * wy * (1 - wx)
           + g[y0, x0 + 1] * (1 - wy) * wx + g[y0 + 1, x0 + 1] * wy * wx)
    out[~inside] = np.nan
    return out


def fetch_zarr_dir(url: str, dest: Path) -> Path:
    """Download a zarr v3 2D array (level 0) directory."""
    dl(url + "/zarr.json", dest / "zarr.json")
    dl(url + "/0/zarr.json", dest / "0" / "zarr.json")
    jm = json.loads((dest / "0" / "zarr.json").read_text())
    # sharded: list keys by probing c/iy/ix is not possible without listing; use S3 listing
    import re
    prefix = url.split(".amazonaws.com/")[1] + "/0/"
    tok = ""
    while True:
        u = f"{S3}/?list-type=2&prefix={prefix}" + (f"&continuation-token={urllib.parse.quote(tok)}" if tok else "")
        x = urllib.request.urlopen(u, timeout=60).read().decode()
        for k in re.findall(r"<Key>([^<]*)</Key>", x):
            rel = k.split("/0/", 1)[1]
            if rel.startswith("c/"):
                dl(f"{S3}/{k}", dest / "0" / rel)
        m = re.search(r"<NextContinuationToken>([^<]*)</NextContinuationToken>", x)
        if not m:
            break
        tok = m.group(1)
    return dest


import urllib.parse, urllib.error


def fetch_ct_cube(vol, origin, arr_cache, side=128):
    z0, y0, x0 = origin
    return np.asarray(arr_cache[z0:z0 + side, y0:y0 + side, x0:x0 + side])


def process_segment(scroll, vol_url, um, seg, m_hi, m_9, lab_rel, cache: Path, out: Path, min_sup=25, max_cubes=None, split="train"):
    assert_allowed(scroll, context=f"segment {seg}")
    base = f"{S3}/{scroll}/segments/{seg}"
    d_hi = cache / scroll / seg / "hi"; d_9 = cache / scroll / seg / "lo"
    for n in ("meta.json", "x.tif", "y.tif", "z.tif"):
        if not dl(f"{base}/mesh/{m_hi}/{n}", d_hi / n):
            raise FileNotFoundError(f"{base}/mesh/{m_hi}/{n}")
        if not dl(f"{base}/mesh/{m_9}/{n}", d_9 / n):
            raise FileNotFoundError(f"{base}/mesh/{m_9}/{n}")
    xyz_hi, sc_hi = read_mesh(d_hi)
    xyz_9, _ = read_mesh(d_9)
    zd = {}
    for k in ("inklabels", "supervision"):
        zd[k] = fetch_zarr_dir(f"{base}/{lab_rel}/{k}.zarr", cache / scroll / seg / f"{k}.zarr")
    ink_arr = zarr.open_array(str(zd["inklabels"] / "0"), mode="r")
    Hc, Wc = ink_arr.shape
    sup_arr = zarr.open_array(str(zd["supervision"] / "0"), mode="r")
    H, W = xyz_hi.shape[:2]; H9, W9 = xyz_9.shape[:2]
    iy, ix = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    cy = np.clip(np.rint(iy / sc_hi).astype(np.int64), 0, Hc - 1)
    cx = np.clip(np.rint(ix / sc_hi).astype(np.int64), 0, Wc - 1)
    g9y, g9x = half_cell(H, W, H9, W9)
    xyz9_on_hi = bilinear(xyz_9, g9y, g9x)
    valid = np.isfinite(xyz_hi).all(-1) & np.isfinite(xyz9_on_hi).all(-1)
    # gather label values only at mesh grid points, in row tiles, to bound RAM on large segments
    sup_g = np.zeros(cy.shape, bool); ink_g = np.zeros(cy.shape, bool)
    for r0 in range(0, H, 256):
        r1 = min(H, r0 + 256)
        y_lo, y_hi = int(cy[r0:r1].min()), int(cy[r0:r1].max()) + 1
        sb = np.asarray(sup_arr[y_lo:y_hi, :]) > 0
        ib = np.asarray(ink_arr[y_lo:y_hi, :]) > 0
        sup_g[r0:r1] = sb[cy[r0:r1] - y_lo, cx[r0:r1]]
        ink_g[r0:r1] = ib[cy[r0:r1] - y_lo, cx[r0:r1]]
    sup_m = sup_g & valid
    ink_m = ink_g
    pts = xyz9_on_hi[sup_m]          # xyz
    ink_f = ink_m[sup_m]
    info = dict(scroll=scroll, segment=seg, hi_shape=[H, W], lo_shape=[H9, W9], label_shape=[Hc, Wc], scale_hi=sc_hi,
                sup_points=int(len(pts)), ink_points=int(ink_f.sum()), split=split)
    if len(pts) == 0:
        info["cubes"] = 0
        return info, []
    zyx = pts[:, ::-1]
    chunks = np.floor(zyx / 128).astype(np.int64)
    uniq, inv = np.unique(chunks, axis=0, return_inverse=True)
    g = zarr.open(vol_url, mode="r")
    a = g["0"]
    rows = []
    order = list(range(len(uniq)))
    if max_cubes is not None and len(order) > max_cubes:
        rng = np.random.default_rng(0)
        order = sorted(rng.choice(order, max_cubes, replace=False).tolist())
    for idx in order:
        sel = inv == idx
        n_sup = int(sel.sum())
        if n_sup < min_sup:
            continue
        cz, cy_, cx_ = (int(v) for v in uniq[idx])
        origin = (cz * 128, cy_ * 128, cx_ * 128)
        assert_allowed(scroll, origin[0], origin[0] + 128, context=f"{seg} chunk {(cz, cy_, cx_)}")
        ct = fetch_ct_cube(vol_url, origin, a)
        if ct.dtype != np.uint8:
            ct = (ct >> 8).astype(np.uint8) if ct.dtype == np.uint16 else ct.astype(np.uint8)
        if ct.shape != (128, 128, 128):
            pad = np.zeros((128, 128, 128), np.uint8); pad[:ct.shape[0], :ct.shape[1], :ct.shape[2]] = ct; ct = pad
        sup = np.zeros((128,) * 3, np.uint8); ink = np.zeros((128,) * 3, np.uint8)
        p = np.rint(zyx[sel]).astype(np.int64) - np.array(origin)
        ok = ((p >= 0) & (p < 128)).all(1)
        p = p[ok]; f = ink_f[sel][ok]
        sup[p[:, 0], p[:, 1], p[:, 2]] = 1
        ink[p[f, 0], p[f, 1], p[f, 2]] = 1
        name = f"{scroll}_{seg.split('-')[0]}_{cz}_{cy_}_{cx_}.npz"
        od = out / split; od.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(od / name, ct=ct, sup=sup, ink=ink, origin_zyx=np.array(origin, np.int64), voxel_um=np.float32(um))
        rows.append(dict(file=f"{split}/{name}", scroll=scroll, segment=seg, volume=vol_url, origin_zyx=list(origin), voxel_um=um,
                         sup_voxels=int(sup.sum()), ink_voxels=int(ink.sum()), split=split,
                         sha256=hashlib.sha256((od / name).read_bytes()).hexdigest()))
    info["cubes"] = len(rows)
    return info, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "train9um")
    ap.add_argument("--cache", type=Path, default=ROOT / "data" / "cache_labels")
    ap.add_argument("--scrolls", nargs="*", default=None)
    ap.add_argument("--max-cubes-per-seg", type=int, default=None)
    ap.add_argument("--val-segments", nargs="*", default=["20260317000000-w035_2026031718", "20251223230000-w031_2025122323_flatboi"],
                    help="segments held out for validation (same non-GP scrolls)")
    a = ap.parse_args()
    manifest, infos = [], []
    t0 = time.time()
    for src in SOURCES:
        if a.scrolls and src["scroll"] not in a.scrolls:
            continue
        for seg, m_hi, m_9, lab in src["segs"]:
            split = "val" if seg in a.val_segments else "train"
            try:
                info, rows = process_segment(src["scroll"], src["vol"], src["um"], seg, m_hi, m_9, lab, a.cache, a.out,
                                             max_cubes=a.max_cubes_per_seg, split=split)
            except Exception as e:
                info = dict(scroll=src["scroll"], segment=seg, error=repr(e)); rows = []
            print(json.dumps(info), flush=True)
            infos.append(info); manifest += rows
    from reserved_guard import audit_manifest
    audit = audit_manifest(manifest)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "manifest.json").write_text(json.dumps(dict(cubes=manifest, segments=infos, reserved_audit=audit,
                                                        elapsed_s=round(time.time() - t0, 1)), indent=1))
    print("TOTAL cubes", len(manifest), "audit", audit, "elapsed", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
