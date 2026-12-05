#!/usr/bin/env python3
"""ストローク品質の指標 ―「画素の一致」ではなく「長く滑らかな 1 本になっているか」を測る。

  Lw        長さ加重の平均ストローク長 (ΣL²/ΣL, px)。インクの大半が長い線に載っているほど大きい
  long_pct  全線長のうち、長さ 80px 以上のストロークが担う割合 (%)
  cp100     線長 100px あたりの制御点数。少ないほど「少ない自由度で滑らか」
  infl100   線長 100px あたりの曲率の符号反転数（うねり）。少ないほど滑らか
  breaks    「本来 1 本なのに切れている」箇所の数: 別ストロークの端どうしが近接し、
            接線がほぼ一直線につながるもの
  n_lines   ペンで引いた線の本数（線とベタの輪郭の線。塗りと、重ね書きの小ストローク detail は除く）
  n_detail  重ね書きの小ストローク（インク溜まりなどを補う点・短い線）の本数。上の指標には入れない
  edge_*    上のうち、ベタの輪郭の線（beta_edge）だけの内訳

Usage: python stroke_metrics.py strokes.json [...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
from trace_v3 import catmull_rom_pts  # noqa: E402


LINE_TAGS = ("line", "beta_edge")


def metrics(doc, tags=LINE_TAGS):
    """tags のストロークだけを数える。既定はペンで引いた線（線とベタの輪郭の線）。"""
    L_all, n_pts, infl, ends = [], 0, 0, []
    for s in doc["strokes"]:
        if s["tag"] not in tags:
            continue
        P = np.array([[p["x"], p["y"], p["r"]] for p in s["points"]], float)
        if len(P) < 2:
            continue
        closed = bool(s.get("closed"))
        C, _ = catmull_rom_pts(P, closed, per_seg=12)
        xy = C[:, :2]
        seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        L = float(seg.sum())
        L_all.append(L)
        n_pts += len(P)
        # 曲率の符号反転（2px 間隔に再サンプルして微小ノイズを無視）
        arc = np.concatenate([[0], np.cumsum(seg)])
        if L > 12:
            u = np.arange(0, L, 2.0)
            q = np.column_stack([np.interp(u, arc, xy[:, 0]), np.interp(u, arc, xy[:, 1])])
            d = np.diff(q, axis=0)
            cross = d[:-1, 0] * d[1:, 1] - d[:-1, 1] * d[1:, 0]
            sg = np.sign(cross[np.abs(cross) > 0.06])  # 約 0.9°/2px 以上の曲がりだけ数える
            infl += int((sg[1:] != sg[:-1]).sum())
        if not closed and L > 6:
            r = float(np.median(P[:, 2]))
            for tip, ref_i in ((0, min(len(xy) - 1, 8)), (-1, max(0, len(xy) - 9))):
                t = xy[tip] - xy[ref_i]
                nt = np.linalg.norm(t)
                if nt > 1e-6:
                    ends.append((s["id"], xy[tip], t / nt, r))
    L_all = np.array(L_all) if L_all else np.zeros(1)
    tot = float(L_all.sum())
    breaks = 0
    if len(ends) > 1:
        pos = np.array([e[1] for e in ends])
        for a, b in cKDTree(pos).query_pairs(9.0):
            ia, pa, ta, ra = ends[a]
            ib, pb, tb, rb = ends[b]
            if ia == ib or np.linalg.norm(pa - pb) > max(4.0, ra + rb + 2.0):
                continue
            if -(ta @ tb) > 0.82:  # 約 35° 以内で一直線
                breaks += 1
    return {"n_lines": int(len(L_all)), "Lw": round(float((L_all ** 2).sum() / max(tot, 1)), 1),
            "long_pct": round(100 * float(L_all[L_all >= 80].sum()) / max(tot, 1), 1),
            "cp100": round(100 * n_pts / max(tot, 1), 2), "infl100": round(100 * infl / max(tot, 1), 2),
            "breaks": breaks}


def edge_metrics(doc):
    """ベタ輪郭の線（beta_edge）の本数・制御点密度・うねり。"""
    m = metrics(doc, tags=("beta_edge",))
    n = sum(1 for s in doc["strokes"] if s["tag"] == "beta_edge")
    return {"n_edges": n, "edge_cp100": m["cp100"] if n else 0.0, "edge_infl100": m["infl100"] if n else 0.0,
            "n_detail": sum(1 for s in doc["strokes"] if s["tag"] == "detail")}


if __name__ == "__main__":
    for p in sys.argv[1:]:
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        print(p, metrics(d), edge_metrics(d))
