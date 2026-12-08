#!/usr/bin/env python3
"""ベタ領域を「輪郭の帯」（線として引く）と「塗り」で表す。

ベタ（太い線の太い部分・影・瞳など）は「輪郭をペンで引いて中を塗る」ものとして表す。輪郭は線でもあるので、
ベタを線から切り離して別に輪郭を取り、あとで線と繋ぎ合わせることはしない（継ぎ目で輪郭が途切れ、
塗りがインクの縁に届かず、線とベタの間が欠けて見えた）:

  * 輪郭の帯   ベタの縁から BAND px の幅を、線のインクとして残す（beta_inner がくり抜く側を返す）。
               線と同じ骨格グラフ・運筆ペアリング・当てはめを通るので、線がベタの縁へ続く所は
               最初から 1 本の骨格で、線とベタの継ぎ目という区別が生じない。
               幅が 2×BAND に満たない所は内側が残らず、全体が太い線として描かれる。
  * 塗り       beta_contour / beta_hole（fill 付きの閉ストローク）。縁はインクの縁（被覆率 0.5 の等高線）にあり、
               ベタの形（外周も、中の白抜きも）は塗りが決める。輪郭の線は塗りの中に収まる
               （trace_v3.snap_band が中心を縁から半径ぶん内側へ戻し、trace_v3.clamp_in_fill が半径を縁までの距離に抑える）。
"""
from __future__ import annotations

import warnings

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import splev, splprep
from scipy.spatial import cKDTree
from skimage.measure import find_contours

import longfit

BAND = 3.0    # 輪郭の帯の幅（px）。骨格は縁から 2px 目を通り、半径およそ 1.3 の線が縁までを覆う
FILL_R = 0.5  # 塗りの閉ストロークの半径（描画には使わない。形式上の値）
EDGE_REACH = 2  # ベタのマスクの外へ、塗りの縁を探しに行く幅（px）。マスクは画素単位で、本当の縁は 1px ほど外にあることがある
HOLE_MIN = 1.0   # 塗りにする白抜きの面積の下限（px²）。これより小さい白は、黒い面のむらとして捨てる
FILL_TOL = 0.25  # 塗りの縁の当てはめの許容（px）
FILL_GAUSS = 0.3  # 等高線の点列（1px 間隔）を均す幅（σ、px）。等高線は画素の格子を横切るたびに折れるので、その折れを取る
FILL_SPLINE = 0.15  # 平滑スプラインに許すずれ（RMS、px）
THIN_WIDTH = 3.0  # 平均の幅（面積 × 2 ÷ 周長）がこれより細い輪郭は、均さずに細かく当てはめる（px）


def beta_inner(beta, min_area=12):
    """ベタのうち、塗りだけで表す内側（縁から BAND px より奥）。小さすぎる内側は残さず、線として描かせる。

    幅 2px 以下の白抜き（ベタの中の細い白い線）は、縁とみなさない: まわりに輪郭の帯を作らない。帯を作ると、
    白い線をはさんで 3〜4px しか離れていない 2 本の輪郭の線になり、均すと互いに寄って、白い線の上に乗る。
    細い白抜きの形は、塗り（beta_hole）だけが持つ。"""
    # 画像の端は縁ではない（まわりを広げてから閉じる。広げないと、端の 1px が閉じる処理で削れて、端に沿って帯ができる）
    closed = ndi.binary_closing(np.pad(beta, 1, mode="edge"), structure=np.ones((3, 3), bool))[1:-1, 1:-1]
    inner = beta & (ndi.distance_transform_edt(closed) > BAND)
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
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # 許容が狭いと、反復の上限に達したという警告が出る（結果は使える）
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
    """開いた辺 → 制御点列 (K, 2)。制御点は点列の上から選ぶ。

    線と同じ最小二乗の当てはめ（longfit.fit_cr_lsq）は使わない。塗りの縁の狭い許容ではほとんど通らず、
    通らなかった辺はこの方法に落ちるので、時間だけかかる（3 枚で 9.5 秒 → 1.0 秒。制御点の数は 4% 減）。"""
    if len(seg) < 4:
        return np.vstack([seg[0], seg[-1]])
    a = np.column_stack([seg, np.full(len(seg), FILL_R)])
    return a[T.fit_catmull_rom(a, False, tol_xy=tol_xy, max_pts=max(80, len(a) // 4))][:, :2]


def _pts(ctrl):
    return [{"x": round(float(q[0]), 2), "y": round(float(q[1]), 2), "r": FILL_R} for q in ctrl]


def _length(xy):
    return round(float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()), 1)


class FillEdge:
    """塗りの縁（多角形）からの距離を測る。インクの側が正。"""

    def __init__(self, fills):
        pts, nrm = [], []
        for f in fills:
            P = np.array([[p["x"], p["y"], p["r"]] for p in f["points"]], float)
            C = longfit.csp_samples(P, True, step=0.25)[:, :2]
            t = np.roll(C, -1, axis=0) - np.roll(C, 1, axis=0)
            n = np.column_stack([-t[:, 1], t[:, 0]]) / np.maximum(np.linalg.norm(t, axis=1), 1e-9)[:, None]
            # 法線をインクの側へ向ける。beta_contour は多角形の中がインク、beta_hole は外がインク
            poly = C.astype(np.float32).reshape(-1, 1, 2)
            ks = np.linspace(0, len(C) - 1, 9).astype(int)
            into = np.mean([cv2.pointPolygonTest(poly, (float(C[k, 0] + 0.3 * n[k, 0]), float(C[k, 1] + 0.3 * n[k, 1])), False) > 0
                            for k in ks]) > 0.5
            if into != (f["tag"] == "beta_contour"):
                n = -n
            pts.append(C)
            nrm.append(n)
        self.pts, self.nrm = np.vstack(pts), np.vstack(nrm)
        self.tree = cKDTree(self.pts)

    def query(self, q):
        """点 (n, 2) → (縁からの距離 (n,)。インクの側が正, 縁から離れてインクの奥へ向かう単位ベクトル (n, 2))"""
        d, i = self.tree.query(np.asarray(q, float))
        v = q - self.pts[i]
        sgn = np.where((v * self.nrm[i]).sum(1) >= 0, 1.0, -1.0)
        u = np.where(d[:, None] > 1e-6, sgn[:, None] * v / np.maximum(d, 1e-6)[:, None], self.nrm[i])
        return sgn * d, u


def fill_strokes(cov, beta, inner, groups, T, tol_xy=None, sigma=None, verbose=False):
    """ベタの塗りを閉ストロークにする。groups はベタ領域の番号の画像（輪郭の線と同じ番号 beta_group を付ける）。

    塗りの縁は、インクの本当の縁に置く: cov が 0.5 の等高線（サブピクセル）。cov は layers の "solid"
    （被覆率。ただしベタの中の黒い画素は、地が暗くて被覆率が低くてもインクとする）。ベタの形（外周も、中の白抜きも）は
    塗りが決める。以前は帯の中心線（縁から BAND/2 px 内側）に置き、縁は輪郭の線に任せていた。輪郭の線は滑らかな
    1 本の線として当てはめるので、白抜きの尖った先が丸まり、細かい凹凸が均され、塗りだけを描くと白が片側 1.5px 広がった。
    当てはめの許容も、線（0.9〜1.3px）より狭くする。内側の塗りが残らない細いベタ（幅 2×BAND 未満）には塗りを作らない。"""
    tol_xy = FILL_TOL if tol_xy is None else tol_xy
    sigma = FILL_SPLINE if sigma is None else sigma
    lab, n = ndi.label(beta)
    keep = beta & np.isin(lab, np.unique(lab[inner])) if n else beta & False
    zone = ndi.binary_dilation(keep, iterations=EDGE_REACH)
    near = ndi.grey_dilation(groups, size=(2 * EDGE_REACH + 3, 2 * EDGE_REACH + 3))
    H, W = beta.shape
    fills = []
    # まわりを 1px 広げておく（画像の端に掛かるベタも、閉じた輪郭になる）
    for c in find_contours(np.pad(np.where(zone, cov, 0.0).astype(np.float64), 1), 0.5):
        if len(c) < 5 or np.abs(c[0] - c[-1]).max() > 1e-6:
            continue
        c = c[:-1, ::-1] - 1.0  # (行, 列) → (x, y)
        area = 0.5 * float(np.sum(c[:, 0] * np.roll(c[:, 1], -1) - np.roll(c[:, 0], -1) * c[:, 1]))
        is_hole = area < 0  # find_contours は、明るい側（インク）を囲む輪郭と、暗い側（白抜き）を囲む輪郭で向きが逆
        if abs(area) < (HOLE_MIN if is_hole else 6.0):
            continue
        gi = near[np.clip(np.round(c[:, 1]).astype(int), 0, H - 1), np.clip(np.round(c[:, 0]).astype(int), 0, W - 1)]
        group = int(np.bincount(gi[gi > 0]).argmax()) if (gi > 0).any() else 0
        tag = "beta_hole" if is_hole else "beta_contour"
        base = {"closed": True, "tag": tag, "pen": "milli", "grade": FILL_R, "ends": ["loop", "loop"],
                "fill": {"gray": 0 if is_hole else 100}, "beta_group": group}
        ring = np.vstack([c, c[:1]])
        width = 2.0 * abs(area) / max(float(np.linalg.norm(np.diff(ring, axis=0), axis=1).sum()), 1e-6)
        if width < THIN_WIDTH:
            # 細い形（白い線、細いハイライト、小さな白抜き）: 均すと、向かい合う縁が互いに寄って痩せ、先が縮む
            # （幅 1px の白い線は、両側が 0.35px ずつ動けば消える）。等高線を 0.5px 間隔に引き直すだけにして、
            # 許容を幅の 1/4 まで狭めて当てはめる
            xy = T.resample(np.column_stack([ring, np.zeros(len(ring))]), 0.5)[:-1, :2]
            if len(xy) < 4:
                continue
            a = np.column_stack([xy, np.full(len(xy), FILL_R)])
            idx = T.fit_catmull_rom(a, True, tol_xy=float(np.clip(0.25 * width, 0.08, tol_xy)), max_pts=max(160, len(a) // 2))
            fills.append({**base, "len": _length(ring), "points": _pts(a[idx])})
            continue
        xy = T.resample(np.column_stack([ring, np.zeros(len(ring))]), 1.0)[:-1, :2]
        if len(xy) < 4:
            continue
        xy[:, 0] = T.gauss_1d(xy[:, 0], FILL_GAUSS, True)
        xy[:, 1] = T.gauss_1d(xy[:, 1], FILL_GAUSS, True)
        n_pts = len(xy)
        corners = T.find_corners(xy, 1.0, True) if n_pts >= 16 else []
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
