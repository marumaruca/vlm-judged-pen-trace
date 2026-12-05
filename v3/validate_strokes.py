#!/usr/bin/env python3
"""Validate a variable-radius-strokes v1 JSON and report quality signals.

Stdlib only. Checks: schema shape, coordinate bounds, radius sanity, and
radius-profile oscillation (sign changes of dr along a stroke — the guideline
forbids small width vibration, especially on long strokes).

Usage: python validate_strokes.py strokes.json [--report report.json]
Exit code 0 = no errors (warnings allowed), 1 = errors.
"""
import argparse, json, math, statistics, sys
from collections import Counter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("json_path")
    ap.add_argument("--report", default=None)
    a = ap.parse_args()
    errors, warnings = [], []
    with open(a.json_path, encoding="utf-8") as f:
        data = json.load(f)
    if data.get("format") != "variable-radius-strokes":
        errors.append(f"format is {data.get('format')!r}, expected 'variable-radius-strokes'")
    if data.get("version") != 1:
        errors.append(f"version is {data.get('version')!r}, expected 1")
    img = data.get("image", {})
    W, H = img.get("width", 0), img.get("height", 0)
    strokes = data.get("strokes", [])
    if not strokes:
        errors.append("no strokes")
    total_pts, radii, tags = 0, [], Counter()
    osc_strokes = []
    for s in strokes:
        sid = s.get("id")
        for field in ("id", "closed", "tag", "points"):
            if field not in s:
                errors.append(f"stroke {sid}: missing field {field}")
        pts = s.get("points", [])
        if len(pts) < 2:
            errors.append(f"stroke {sid}: only {len(pts)} point(s)")
        total_pts += len(pts)
        tags[s.get("tag", "")] += 1
        rs = []
        for p in pts:
            if not (0 <= p["x"] <= W and 0 <= p["y"] <= H):
                warnings.append(f"stroke {sid}: point out of bounds ({p['x']}, {p['y']})")
                break
            if p["r"] <= 0:
                errors.append(f"stroke {sid}: non-positive radius {p['r']}")
            rs.append(p["r"])
            radii.append(p["r"])
        # oscillation: count sign changes of dr, ignoring micro deltas
        signs = []
        for r0, r1 in zip(rs, rs[1:]):
            d = r1 - r0
            if abs(d) > 0.05:
                signs.append(1 if d > 0 else -1)
        changes = sum(1 for x, y in zip(signs, signs[1:]) if x != y)
        length = sum(math.hypot(p1["x"] - p0["x"], p1["y"] - p0["y"]) for p0, p1 in zip(pts, pts[1:]))
        if changes >= 5 and length > 80:
            osc_strokes.append({"id": sid, "sign_changes": changes, "length_px": round(length)})
    if osc_strokes:
        warnings.append(f"{len(osc_strokes)} long stroke(s) with radius oscillation (>=5 sign changes): {osc_strokes[:10]}")
    report = {
        "file": a.json_path,
        "image": {"width": W, "height": H, "filename": img.get("filename")},
        "stroke_count": len(strokes),
        "total_points": total_pts,
        "avg_points_per_stroke": round(total_pts / len(strokes), 2) if strokes else 0,
        "radius": {"min": min(radii) if radii else None,
                   "median": statistics.median(radii) if radii else None,
                   "max": max(radii) if radii else None},
        "tags": dict(tags),
        "errors": errors,
        "warnings": warnings,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if a.report:
        with open(a.report, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
