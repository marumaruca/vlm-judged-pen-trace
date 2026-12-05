#!/usr/bin/env python3
"""ベタ領域を「輪郭の帯」と「内側の塗り」に分ける。

ベタ（太い線の太い部分・影・瞳など）は「輪郭をペンで引いて中を塗る」ものとして表す。輪郭は線でもあるので、
ベタを線から切り離して別に輪郭を取り、あとで線と繋ぎ合わせることはしない（継ぎ目で輪郭が途切れ、
塗りがインクの縁に届かず、線とベタの間が欠けて見えた）:

  * 輪郭の帯   ベタの縁から BAND px の幅を、線のインクとして残す（beta_inner がくり抜く側を返す）。
               線と同じ骨格グラフ・運筆ペアリング・当てはめを通るので、線がベタの縁へ続く所は
               最初から 1 本の骨格で、線とベタの継ぎ目という区別が生じない。
               幅が 2×BAND に満たない所は内側が残らず、全体が太い線として描かれる。
  * 内側の塗り beta_contour / beta_hole（fill 付きの閉ストローク）。帯の中心線まで広げてあり、
               輪郭の線の下にもぐる。インクの縁を決めるのは輪郭の線で、塗りは内側を埋めるだけ。
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import splev, splprep
from scipy.spatial import cKDTree

import longfit

BAND = 3.0    # 輪郭の帯の幅（px）。骨格は縁から 2px 目を通り、半径 1.5 の線が縁までを覆う
FILL_R = 0.5  # 塗りの閉ストロークの半径（描画には使わない。形式上の値）


def beta_inner(beta, min_area=12):
    """ベタのうち、塗りだけで表す内側（縁から BAND px より奥）。小さすぎる内側は残さず、線として描かせる。"""
    inner = ndi.distance_transform_edt(beta) > BAND
    lab, n = ndi.label(inner)
    if n:
        area = ndi.sum_labels(inner, lab, np.arange(1, n + 1))
        inner &= np.isin(lab, np.arange(1, n + 1)[area >= min_area])
    return inner


def _smooth(seg, sigma, closed=False, max_dev=None):
    """1px 間隔の輪郭の点列を平滑スプラインに引き直す。sigma は許す RMS のずれ（px）。
    平滑スプラインは許容を 1 か所に集めることがあるので、どの点も max_dev を超えて動かないところまで
    sigma を下げていく（形の出っ張りを削らないため）。開いた辺の両端は角なので動かさない。"""
    n = len(seg)
    if n < 8:
        return seg
    max_dev = 1.8 * sigma if max_dev is None else max_dev
    for _ in range(6):
        try:
            if closed:
                tck, _u = splprep([seg[:, 0], seg[:, 1]], s=n * sigma * sigma, k=3, per=True)
            else:
                w = np.ones(n)
                w[0] = w[-1] = 8.0
                tck, _u = splprep([seg[:, 0], seg[:, 1]], w=w, s=n * sigma * sigma, k=3)
            sm = np.column_stack(splev(np.linspace(0, 1, n), tck))
        except Exception:
            return seg
        if not closed:
            sm[0], sm[-1] = seg[0], seg[-1]
        if cKDTree(sm).query(seg)[0].max() <= max_dev:
            return sm
        sigma *= 0.7
    return seg


def _fit_open(seg, T, tol_xy):
    """開いた辺 → 制御点列 (K, 2)。"""
    if len(seg) < 4:
        return np.vstack([seg[0], seg[-1]])
    a = np.column_stack([seg, np.full(len(seg), FILL_R)])
    ctrl = longfit.fit_cr_lsq(a, tol_xy, 0.3)
    if ctrl is None:
        ctrl = a[T.fit_catmull_rom(a, False, tol_xy=tol_xy, max_pts=max(80, len(a) // 4))]
    return np.asarray(ctrl)[:, :2]


def _pts(ctrl):
    return [{"x": round(float(q[0]), 2), "y": round(float(q[1]), 2), "r": FILL_R} for q in ctrl]


def _length(xy):
    return round(float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()), 1)


def fill_strokes(beta, inner, groups, T, tol_xy=0.8, sigma=0.8, verbose=False):
    """内側の塗りを閉ストロークにする。groups はベタ領域の番号の画像（輪郭の線と同じ番号 beta_group を付ける）。

    塗りの縁は、帯の中心線（ベタの縁から BAND/2 px 内側）に置く。輪郭の線（半径およそ BAND/2）と
    2px ほど重なるので、線を均したり当てはめたりして動いても、線と塗りの間に隙間は出ない。"""
    reg = ndi.distance_transform_edt(beta) > BAND * 0.5
    lab, n = ndi.label(reg)
    if n:
        reg &= np.isin(lab, np.unique(lab[inner]))
    cs, hier = cv2.findContours(reg.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    fills = []
    for ci, c in enumerate(cs):
        c = c[:, 0, :].astype(float)
        is_hole = hier[0][ci][3] >= 0
        if len(c) < 8 or abs(cv2.contourArea(c.astype(np.float32))) < 6:
            continue
        group = int(groups[int(c[0, 1]), int(c[0, 0])])
        c[:, 0] = T.gauss_1d(c[:, 0], 1.3, True)
        c[:, 1] = T.gauss_1d(c[:, 1], 1.3, True)
        xy = T.resample(np.column_stack([np.vstack([c, c[:1]]), np.zeros(len(c) + 1)]), 1.0)[:-1, :2]
        n_pts = len(xy)
        corners = T.find_corners(xy, 1.0, True) if n_pts >= 24 else []
        tag = "beta_hole" if is_hole else "beta_contour"
        base = {"closed": True, "tag": tag, "pen": "milli", "grade": FILL_R, "ends": ["loop", "loop"],
                "fill": {"gray": 0 if is_hole else 100}, "beta_group": group}
        if not corners:
            sm = _smooth(np.vstack([xy, xy[:1]]), sigma, closed=True)[:-1]
            a = np.column_stack([sm, np.full(len(sm), FILL_R)])
            idx = T.fit_catmull_rom(a, True, tol_xy=tol_xy, max_pts=max(160, len(a) // 4))
            fills.append({**base, "len": _length(np.vstack([a[:, :2], a[:1, :2]])), "points": _pts(a[idx])})
            continue
        # 角のある形: 角で辺に分けて当てはめ、制御点を連結する。角は前の辺の終点と次の辺の始点で二重点になる
        xy = np.roll(xy, -corners[0], axis=0)
        cut = [k - corners[0] for k in corners] + [n_pts]
        ring = np.vstack([xy, xy[:1]])
        chain, total = [], 0.0
        for a, b in zip(cut[:-1], cut[1:]):
            seg = _smooth(ring[a:b + 1], sigma)
            chain.append(_fit_open(seg, T, tol_xy))
            total += _length(seg)
        fills.append({**base, "len": round(total, 1), "points": _pts(np.vstack(chain))})
    if verbose:
        print(f"  beta: {len(fills)} fills ({sum(len(f['points']) for f in fills)} pts)")
    return fills
