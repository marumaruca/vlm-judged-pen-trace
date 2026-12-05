#!/usr/bin/env python3
"""v3 確認ビュー: 元絵｜清書レンダ｜トポロジー（ストロークごとに色分け、端点種別を印）を拡大して並べる。

Usage: python views_v3.py input.png strokes.json -o out.png --box x0,y0,x1,y1 [--zoom 3]
端点の印: 緑=入り抜き(taper) 青=止め(stop) 赤=衝突端(junction) 橙=角(corner) 紫=ベタ接続(beta)
"""
from __future__ import annotations

import argparse
import colorsys
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from render_v3 import render  # noqa: E402
from trace_v3 import catmull_rom_pts  # noqa: E402

END_COL = {"taper": (40, 170, 60), "stop": (40, 90, 230), "junction": (230, 40, 40),
           "corner": (240, 150, 20), "beta": (160, 60, 200), "border": (120, 120, 120)}


def topo(doc, box, zoom):
    x0, y0, x1, y1 = box
    W, H = (x1 - x0) * zoom, (y1 - y0) * zoom
    img = np.full((H, W, 3), 255, np.uint8)
    sh = 4
    f = 1 << sh
    for s in doc["strokes"]:
        P = np.array([[p["x"], p["y"], p["r"]] for p in s["points"]], float)
        if P[:, 0].max() < x0 - 5 or P[:, 0].min() > x1 + 5 or P[:, 1].max() < y0 - 5 or P[:, 1].min() > y1 + 5:
            continue
        hue = (s["id"] * 0.618034) % 1.0
        col = tuple(int(c * 255) for c in colorsys.hsv_to_rgb(hue, 0.75, 0.8))
        C, _ = catmull_rom_pts(P, bool(s.get("closed")), per_seg=14)
        T = lambda x, y: (int(round((x - x0 + 0.5) * zoom * f)), int(round((y - y0 + 0.5) * zoom * f)))
        for (ax, ay, ar), (bx, by, br) in zip(C, C[1:]):
            cv2.line(img, T(ax, ay), T(bx, by), col, max(1, int(round((ar + br) * zoom * 0.8))), cv2.LINE_AA, sh)
        for p in P:
            cv2.circle(img, T(p[0], p[1]), int(1.6 * f), (0, 0, 0), -1, cv2.LINE_AA, sh)
        if not s.get("closed"):
            for end, p in zip(s.get("ends", ["", ""]), (P[0], P[-1])):
                c = END_COL.get(end)
                if c:
                    cv2.circle(img, T(p[0], p[1]), int(4.5 * f), c, 2, cv2.LINE_AA, sh)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image"); ap.add_argument("json_path")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--box", required=True)
    ap.add_argument("--zoom", type=int, default=3)
    ap.add_argument("--topo-only", action="store_true")
    a = ap.parse_args()
    box = [int(v) for v in a.box.split(",")]
    x0, y0, x1, y1 = box
    doc = json.loads(Path(a.json_path).read_text(encoding="utf-8"))
    if a.topo_only:
        Image.fromarray(topo(doc, box, a.zoom)).save(a.out)
        return
    orig = np.asarray(Image.open(a.image).convert("RGB"))[y0:y1, x0:x1]
    ren = render(doc)[y0:y1, x0:x1]
    z = a.zoom
    up = lambda im: cv2.resize(im, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC)
    ren3 = np.stack([up(ren)] * 3, -1)
    sep = np.full((orig.shape[0] * z, 6, 3), 200, np.uint8)
    Image.fromarray(np.hstack([up(orig), sep, ren3, sep, topo(doc, box, z)])).save(a.out)


if __name__ == "__main__":
    main()
