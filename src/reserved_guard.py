"""Hard guard: refuse any training/pseudo-label/tuning region that touches a reserved region.

Rule (https://scrollprize.org/prizes, 3D Ink Detection Prize): reserved = highest-z third of each
of the 13 eligible 8-9 um Grand Prize volumes, plus any other scan of the same physical region.
We enforce the stricter reading: NO voxel of any Grand Prize scroll, at any z and any resolution,
may be used. Non-GP scrolls are allowed.
"""
from __future__ import annotations
import ast
import csv
from pathlib import Path

GP_TABLE = Path(__file__).resolve().parents[1] / "data" / "gp_volumes.tsv"


def load_gp(path: Path = GP_TABLE) -> dict[str, dict]:
    gp = {}
    with open(path) as f:
        lines = []
        for line in f:
            if not line.strip():
                break  # table ends at the first blank line
            lines.append(line)
        for row in csv.DictReader(lines, delimiter="\t"):
            if not row["scroll"].startswith("PHerc"):
                continue
            gp[row["scroll"]] = {
                "volume": row["volume"],
                "shape": ast.literal_eval(row["shape_zyx"]),
                "reserved_z_start": int(row["reserved_z_start(top third)"]),
            }
    assert len(gp) == 13, f"expected 13 GP scrolls, got {len(gp)}"
    return gp


GP = load_gp()


class ReservedRegionError(AssertionError):
    pass


def assert_allowed(scroll: str, z0: int | None = None, z1: int | None = None, context: str = "") -> None:
    """Raise if scroll is a Grand Prize scroll (any z). z0/z1 are level-0 voxel bounds."""
    if scroll in GP:
        info = GP[scroll]
        where = f" z=[{z0},{z1})" if z0 is not None else ""
        kind = ""
        if z0 is not None and z1 is not None:
            kind = " (RESERVED top-third)" if z1 > info["reserved_z_start"] else " (GP scroll, lower z: excluded by stricter policy)"
        raise ReservedRegionError(f"BLOCKED {scroll}{where}{kind} {context}".strip())


def audit_manifest(rows: list[dict], side: int = 128) -> dict:
    bad = []
    for r in rows:
        try:
            o = r["origin_zyx"]
            assert_allowed(r["scroll"], int(o[0]), int(o[0]) + side, context=r.get("file", ""))
        except ReservedRegionError as e:
            bad.append(str(e))
    if bad:
        raise ReservedRegionError(f"{len(bad)} violations: {bad[:5]}")
    return {"rows": len(rows), "violations": 0, "gp_scrolls_checked": sorted(GP)}
