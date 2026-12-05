#!/usr/bin/env python3
"""judge 用シート: VLM に見せる画像を 1 枚だけ作る（元絵｜v3 清書、同じ 8x8 グリッド付き）。

右側には「判断が要るもの」だけ番号を振る:
  T<n> (青)   トーン境界の候補線 ― 線にするなら accept_tone_edges に番号を書く
  B<id> (赤縁) ベタと判定した領域 ― トーンの誤判定なら reject_betas に番号を書く
  X<n> (橙ほか) 地を問わずに拾った短い線のまとまり ― トーンの質感（粒・織り目）なら drop_textures に番号を書く
              （隣のまとまりと見分けられるよう、まとまりごとに色を変える。ラベルは同じ色）
VLM の出力は ops.json（選択式・セル指定のみ。座標は書かせない）。

Usage: python judge_sheet.py input.png outdir [--size 800]
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from render_v3 import render  # noqa: E402
from trace_v3 import catmull_rom_pts  # noqa: E402

GRID = 8
X_COLORS = [(255, 140, 0), (210, 0, 190), (0, 150, 60), (0, 150, 170), (130, 70, 230), (150, 100, 0)]
COLS = "ABCDEFGH"


def draw_grid(img, size):
    c = size // GRID
    for i in range(1, GRID):
        cv2.line(img, (i * c, 0), (i * c, size), (150, 200, 150), 1)
        cv2.line(img, (0, i * c), (size, i * c), (150, 200, 150), 1)
    for gy in range(GRID):
        for gx in range(GRID):
            cv2.putText(img, COLS[gx] + str(gy + 1), (gx * c + 3, gy * c + 13),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 130, 0), 1, cv2.LINE_AA)


def label(img, text, x, y, col):
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
    cv2.rectangle(img, (x - 1, y - h - 2), (x + w + 1, y + 2), (255, 255, 255), -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("outdir")
    ap.add_argument("--size", type=int, default=800)
    ap.add_argument("--max-cands", type=int, default=40)
    a = ap.parse_args()
    out = Path(a.outdir)
    doc = json.loads((out / "strokes.json").read_text(encoding="utf-8"))
    cj = json.loads((out / "candidates.json").read_text(encoding="utf-8"))
    cands, textures = cj["tone_edges"][:a.max_cands], cj.get("textures", [])
    sc = a.size / doc["image"]["width"]
    orig = cv2.resize(np.asarray(Image.open(a.image).convert("RGB")), (a.size, a.size), interpolation=cv2.INTER_AREA)
    ren = cv2.resize(render(doc), (a.size, a.size), interpolation=cv2.INTER_AREA)
    right = np.stack([ren] * 3, -1).copy()
    by_id = {s["id"]: s for s in doc["strokes"]}
    for g in textures:
        col = X_COLORS[(g["gid"] - 1) % len(X_COLORS)]
        for sid in g["stroke_ids"]:
            s = by_id[sid]
            P = np.array([[p["x"], p["y"], p["r"]] for p in s["points"]], float)
            C, _ = catmull_rom_pts(P, s["closed"], per_seg=6)
            cv2.polylines(right, [np.round(C[:, :2] * sc).astype(np.int32)], False, col, 1, cv2.LINE_AA)
    betas = [s for s in doc["strokes"] if s["tag"] == "beta_contour"]
    for s in betas:
        P = np.array([[p["x"], p["y"]] for p in s["points"]]) * sc
        cv2.polylines(right, [np.round(P).astype(np.int32)], True, (220, 40, 40), 1, cv2.LINE_AA)
    for s in cands:
        P = np.array([[p["x"], p["y"], p["r"]] for p in s["points"]], float)
        C, _ = catmull_rom_pts(P, s["closed"], per_seg=8)
        cv2.polylines(right, [np.round(C[:, :2] * sc).astype(np.int32)], s["closed"], (30, 90, 240), 2, cv2.LINE_AA)
    for s in betas:
        P = np.array([[p["x"], p["y"]] for p in s["points"]]) * sc
        i = int(np.argmin(P[:, 1]))
        label(right, "B%d" % s["id"], int(P[i, 0]), int(P[i, 1]) + 12, (200, 0, 0))
    for s in cands:
        p = s["points"][len(s["points"]) // 2]
        label(right, "T%d" % s["cid"], int(p["x"] * sc) + 2, int(p["y"] * sc), (20, 60, 220))
    for g in textures:
        label(right, "X%d(%d)" % (g["gid"], g["count"]), int(g["at"][0] * sc) + 2, int(g["at"][1] * sc),
              tuple(int(0.75 * v) for v in X_COLORS[(g["gid"] - 1) % len(X_COLORS)]))
    draw_grid(orig, a.size)
    draw_grid(right, a.size)
    sheet = np.hstack([orig, np.full((a.size, 4, 3), 90, np.uint8), right])
    Image.fromarray(sheet).save(out / "judge_sheet.png")
    print("judge sheet:", out / "judge_sheet.png", sheet.shape[:2], f"cands={len(cands)} betas={len(betas)} textures={len(textures)}")


if __name__ == "__main__":
    main()
