#!/usr/bin/env python3
"""v3 レンダラ: CLIP STUDIO のベクター線と同じ補間（uniform Catmull-Rom、線幅は制御点間で線形）+ ベタ fill。

Usage: python render_v3.py strokes.json -o prefix [--original input.png] [--no-fill]
出力: prefix_render.png / prefix_compare.png / prefix_overlay.png と、
      元画像のインク層に対する再現率・適合率（VLM なしの自動品質指標）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import longfit  # noqa: E402


def render(doc, ss=4, fill=True, only_ids=None):
    """strokes.json を描いた画像（uint8、白地に黒）。補間と線幅は CLIP STUDIO のベクター線に合わせてある（longfit.raster）。"""
    strokes = [s for s in doc["strokes"] if only_ids is None or s["id"] in only_ids]
    cov = longfit.raster(strokes, (doc["image"]["height"], doc["image"]["width"]), ss=ss, fill=fill)
    return np.round(255.0 * (1.0 - cov)).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("json_path")
    ap.add_argument("-o", "--out-prefix", required=True)
    ap.add_argument("--original", default=None)
    ap.add_argument("--no-fill", action="store_true")
    a = ap.parse_args()
    doc = json.loads(Path(a.json_path).read_text(encoding="utf-8"))
    ren = render(doc, fill=not a.no_fill)
    Image.fromarray(ren).save(a.out_prefix + "_render.png")
    if a.original:
        orig = np.asarray(Image.open(a.original).convert("L"))
        Image.fromarray(np.hstack([orig, ren])).save(a.out_prefix + "_compare.png")
        ov = np.stack([orig] * 3, -1).astype(np.float32) * 0.45 + 255 * 0.55
        m = ren < 128
        ov[m] = (230, 30, 30)
        Image.fromarray(ov.astype(np.uint8)).save(a.out_prefix + "_overlay.png")
        from layers import separate_layers
        ink = separate_layers(orig)["ink"]
        kern = np.ones((3, 3), np.uint8)
        ink_d = cv2.dilate(ink.astype(np.uint8), kern) > 0
        m_d = cv2.dilate(m.astype(np.uint8), kern) > 0
        rec = (ink & m_d).sum() / max(ink.sum(), 1)
        prec = (m & ink_d).sum() / max(m.sum(), 1)
        print(f"ink recall={rec*100:.1f}%  precision={prec*100:.1f}%  (1px tolerance)")


if __name__ == "__main__":
    main()
