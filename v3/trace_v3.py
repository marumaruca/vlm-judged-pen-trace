#!/usr/bin/env python3
"""pen-trace v3: 決定的トレーサ（VLM を使わずに清書ストロークを作る段）。

  入力画像 → [A] レイヤ分離（線／ベタ／トーン）                     layers.py
           → ベタは内側だけをくり抜き、輪郭の帯を線のインクとして残す（輪郭も線として引く）   betafit.py
           → [B] 線と輪郭の帯の骨格グラフ（節点＝端点・交点、枝＝画素列）
           → [C] 交点での運筆ペアリング（最も真っ直ぐ続く枝どうしを 1 本に）
           → [D] 線幅＝断面の被覆率の積分で実測（サブピクセル）。交点の膨らみを除き、平滑化。grade はラベル。
                 入り抜き／止めは「元画像の線端が細っているか」で決める
           → [E] 本当の尖りでだけ分割 → 切れた片を 1 本の滑らかな線で通せるなら統合   longfit.py
           → [F] 衝突端を相手ストロークの中心線へスナップ
           → 制御点の位置と半径を最小二乗で当てはめ（許容内で最少の点数）        longfit.py
           → [G] ベタの塗りを閉ストローク（fill 付き）にする。縁はインクの縁（当てはめの前に作る）   betafit.py
              輪郭の帯を通る線は、塗りの縁から半径ぶん内側へ戻して当てはめ、半径を縁までの距離に抑える
           → 既に描かれたインクしか担わない短片を捨てる                                longfit.py
           → 線・輪郭・塗りを描いて残るインクの塊を、重ね書きの小ストロークで補う        longfit.py

パラメータは全画像で固定。意味の判断が要る箇所は候補として出力し、judge（VLM）が選ぶ。

Usage:
  python trace_v3.py input.png -o outdir [--profile recall|clean]   # strokes.json / strokes.clip / candidates.json / layers.png
  --profile: 細線の拾い方（layers.separate_layers）。recall（既定）は漏れを減らす版で、トーンの粒の並びも短い線として出し、
             judge がまとまりごとに落とす。clean は黒に近い細線だけを拾う版で、余分な線は少ないが、トーンの上の線が漏れる
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.interpolate import splev, splprep
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from layers import PROFILES, layer_preview, separate_layers
import betafit
import longfit

GRADES = [0.45, 0.65, 0.9, 1.25, 1.7, 2.3, 3.1, 4.2, 5.6, 7.5, 10.0]


# ----------------------------------------------------------------------------
# [B] 骨格グラフ
# ----------------------------------------------------------------------------
def build_graph(skel: np.ndarray):
    H, W = skel.shape
    ys, xs = np.nonzero(skel)
    n = len(ys)
    idx = -np.ones((H + 2, W + 2), np.int64)
    idx[ys + 1, xs + 1] = np.arange(n)
    nbrs = [[] for _ in range(n)]
    for i in range(n):
        y, x = ys[i] + 1, xs[i] + 1
        u, d, l, r = idx[y - 1, x], idx[y + 1, x], idx[y, x - 1], idx[y, x + 1]
        nb = nbrs[i]
        for q in (u, d, l, r):
            if q >= 0:
                nb.append(q)
        # 斜めの連結は、4近傍を共有しない場合だけ（階段の三角を作らない）
        if u < 0 and l < 0 and idx[y - 1, x - 1] >= 0: nb.append(idx[y - 1, x - 1])
        if u < 0 and r < 0 and idx[y - 1, x + 1] >= 0: nb.append(idx[y - 1, x + 1])
        if d < 0 and l < 0 and idx[y + 1, x - 1] >= 0: nb.append(idx[y + 1, x - 1])
        if d < 0 and r < 0 and idx[y + 1, x + 1] >= 0: nb.append(idx[y + 1, x + 1])
    deg = np.array([len(v) for v in nbrs])
    is_node = deg != 2

    # 節点画素のクラスタ化
    cluster = -np.ones(n, np.int64)
    nodes = []  # dict(pix=[...], pos=(x,y))
    for i in np.nonzero(is_node)[0]:
        if cluster[i] >= 0:
            continue
        cid = len(nodes)
        stack, pix = [i], []
        cluster[i] = cid
        while stack:
            p = stack.pop()
            pix.append(p)
            for q in nbrs[p]:
                if is_node[q] and cluster[q] < 0:
                    cluster[q] = cid
                    stack.append(q)
        nodes.append({"pix": pix, "pos": (float(xs[pix].mean()), float(ys[pix].mean()))})

    visited = np.zeros(n, bool)
    edges = []  # dict(a, b, path=[(x,y)...])  path は a→b、両端は節点位置
    for cid, nd in enumerate(nodes):
        for p in nd["pix"]:
            for q in nbrs[p]:
                if is_node[q] or visited[q]:
                    continue
                path = [q]
                visited[q] = True
                prev, cur = p, q
                while True:
                    nxt = [t for t in nbrs[cur] if t != prev]
                    if not nxt:
                        break
                    t = nxt[0]
                    if is_node[t]:
                        prev, cur = cur, t
                        break
                    if visited[t]:
                        prev, cur = cur, t
                        break
                    visited[t] = True
                    path.append(t)
                    prev, cur = cur, t
                b = cluster[cur] if is_node[cur] else cid
                pts = [nd["pos"]] + [(float(xs[k]), float(ys[k])) for k in path] + [nodes[b]["pos"]]
                edges.append({"a": cid, "b": int(b), "path": pts})
    # 節点の無い閉ループ
    loops = []
    for i in range(n):
        if is_node[i] or visited[i]:
            continue
        path = [i]
        visited[i] = True
        prev, cur = -1, i
        while True:
            nxt = [t for t in nbrs[cur] if t != prev and not visited[t]]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
            visited[cur] = True
            path.append(cur)
        loops.append([(float(xs[k]), float(ys[k])) for k in path])
    return nodes, edges, loops


def path_len(p):
    a = np.asarray(p)
    return float(np.linalg.norm(np.diff(a, axis=0), axis=1).sum()) if len(a) > 1 else 0.0


def simplify_graph(nodes, edges, edt):
    """骨格のひげ（スパー）除去と、X 交差の短い橋の縮約。"""
    H, W = edt.shape

    def node_r(nd):
        x, y = nd["pos"]
        return float(edt[min(H - 1, max(0, int(round(y)))), min(W - 1, max(0, int(round(x))))])

    for _ in range(3):
        deg = np.zeros(len(nodes), int)
        for e in edges:
            deg[e["a"]] += 1
            deg[e["b"]] += 1
        changed = False
        keep = []
        for e in edges:
            a, b = e["a"], e["b"]
            L = path_len(e["path"])
            if a != b:
                tip, junc = (a, b) if deg[a] == 1 else (b, a)
                if deg[tip] == 1 and deg[junc] >= 3 and L < 1.5 * node_r(nodes[junc]) + 2.5:
                    changed = True
                    deg[junc] -= 1
                    deg[tip] -= 1
                    continue
            keep.append(e)
        edges = keep
        # 橋の縮約
        remap = list(range(len(nodes)))

        def find(i):
            while remap[i] != i:
                remap[i] = remap[remap[i]]
                i = remap[i]
            return i

        keep = []
        for e in edges:
            a, b = find(e["a"]), find(e["b"])
            L = path_len(e["path"])
            if a != b and deg[e["a"]] >= 3 and deg[e["b"]] >= 3 and \
                    L < 1.2 * max(node_r(nodes[a]), node_r(nodes[b])) + 2.0:
                pa, pb = nodes[a]["pos"], nodes[b]["pos"]
                nodes[a]["pos"] = ((pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2)
                remap[b] = a
                changed = True
                continue
            keep.append(e)
        for e in keep:
            a, b = find(e["a"]), find(e["b"])
            if a != e["a"]:
                e["path"][0] = nodes[a]["pos"]
            if b != e["b"]:
                e["path"][-1] = nodes[b]["pos"]
            e["path"][0] = nodes[a]["pos"]
            e["path"][-1] = nodes[b]["pos"]
            e["a"], e["b"] = a, b
        edges = keep
        if not changed:
            break
    return nodes, edges


# ----------------------------------------------------------------------------
# [C] 交点での運筆ペアリング
# ----------------------------------------------------------------------------
def out_direction(path, from_start: bool, r_node: float):
    p = np.asarray(path if from_start else path[::-1], float)
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    arc = np.concatenate([[0], np.cumsum(seg)])
    a1 = min(max(2.0, r_node), arc[-1] * 0.4)
    a2 = min(a1 + max(9.0, 2.5 * r_node), arc[-1])
    i1 = int(np.searchsorted(arc, a1))
    i2 = max(i1 + 1, int(np.searchsorted(arc, a2)))
    i2 = min(i2, len(p) - 1)
    i1 = min(i1, i2 - 1) if i2 > 0 else 0
    v = p[i2] - p[i1]
    nv = np.linalg.norm(v)
    return v / nv if nv > 1e-6 else np.zeros(2)


def pair_and_chain(nodes, edges, edt, max_dev_deg=38.0):
    H, W = edt.shape
    inc = [[] for _ in nodes]  # (eid, side)
    for eid, e in enumerate(edges):
        inc[e["a"]].append((eid, 0))
        inc[e["b"]].append((eid, 1))
    partner = {}
    for v, ends in enumerate(inc):
        if len(ends) < 2:
            continue
        if len(ends) == 2:
            if ends[0][0] != ends[1][0]:
                partner[ends[0]] = ends[1]
                partner[ends[1]] = ends[0]
            continue
        x, y = nodes[v]["pos"]
        rv = float(edt[min(H - 1, max(0, int(round(y)))), min(W - 1, max(0, int(round(x))))])
        dirs = [out_direction(edges[eid]["path"], side == 0, rv) for eid, side in ends]
        cands = []
        for i in range(len(ends)):
            for j in range(i + 1, len(ends)):
                if ends[i][0] == ends[j][0]:
                    continue
                c = float(np.clip(-(dirs[i] @ dirs[j]), -1, 1))
                dev = math.degrees(math.acos(c))
                if dev <= max_dev_deg:
                    cands.append((dev, i, j))
        used = set()
        for dev, i, j in sorted(cands):
            if i in used or j in used:
                continue
            used.add(i); used.add(j)
            partner[ends[i]] = ends[j]
            partner[ends[j]] = ends[i]

    used_e = [False] * len(edges)
    strokes = []  # dict(pts=[(x,y)], n0, n1, closed)

    def walk(eid, side):
        """(eid, side) を始点側として辿る。"""
        pts, start_node = [], (edges[eid]["a"] if side == 0 else edges[eid]["b"])
        cur = (eid, side)
        closed = False
        while True:
            e = edges[cur[0]]
            used_e[cur[0]] = True
            p = e["path"] if cur[1] == 0 else e["path"][::-1]
            pts.extend(p if not pts else p[1:])
            far = (cur[0], 1 - cur[1])
            end_node = e["b"] if cur[1] == 0 else e["a"]
            nx = partner.get(far)
            if nx is None:
                break
            if used_e[nx[0]]:
                closed = nx == (eid, side)
                break
            cur = nx
        return {"pts": pts, "n0": start_node, "n1": end_node, "closed": closed}

    for eid in range(len(edges)):
        for side in (0, 1):
            if not used_e[eid] and (eid, side) not in partner:
                strokes.append(walk(eid, side))
    for eid in range(len(edges)):
        if not used_e[eid]:
            s = walk(eid, 0)
            s["closed"] = True
            strokes.append(s)
    return strokes, inc


def bridge_gaps(raw, deg, g_s, B, max_gap=12.0, tan_deg=24.0, chord_deg=18.0):
    """かすれで途切れた線の再連結。自由端どうしが一直線上にあり、かつ隙間に薄いインクの
    痕跡がある場合だけ繋ぐ（意図的な破線＝隙間が紙の白のままのものは繋がない）。"""
    H, W = g_s.shape
    ct, cc = math.cos(math.radians(tan_deg)), math.cos(math.radians(chord_deg))
    total = 0
    for _ in range(3):
        eps = []
        for si, s in enumerate(raw):
            if s is None or s["closed"] or len(s["pts"]) < 4:
                continue
            p = np.asarray(s["pts"], float)
            for end, nid in ((0, s["n0"]), (1, s["n1"])):
                if nid < 0 or deg[nid] != 1:
                    continue
                q = p if end == 0 else p[::-1]
                k = min(len(q) - 1, 9)
                t = q[0] - q[k]
                nt = np.linalg.norm(t)
                if nt < 3:
                    continue
                eps.append((si, end, q[0], t / nt))
        if len(eps) < 2:
            break
        pos = np.array([e[2] for e in eps])
        tree = cKDTree(pos)
        cands = []
        for a, b in tree.query_pairs(max_gap):
            sa, ea, pa, ta = eps[a]
            sb, eb, pb, tb = eps[b]
            if sa == sb:
                continue
            d = pb - pa
            dist = np.linalg.norm(d)
            if dist < 0.5:
                continue
            u = d / dist
            if -(ta @ tb) < ct or ta @ u < cc or -(tb @ u) < cc:
                continue
            m = max(3, int(dist))
            xs = np.clip(np.round(np.linspace(pa[0], pb[0], m)).astype(int), 0, W - 1)
            ys = np.clip(np.round(np.linspace(pa[1], pb[1], m)).astype(int), 0, H - 1)
            if g_s[ys, xs].mean() > B[ys, xs].mean() * 0.88:
                continue
            cands.append((dist + 20 * (1 + (ta @ tb)), a, b))
        used, merged = set(), 0
        for _, a, b in sorted(cands):
            sa, ea = eps[a][0], eps[a][1]
            sb, eb = eps[b][0], eps[b][1]
            if sa in used or sb in used:
                continue
            used.add(sa); used.add(sb)
            A, Bs = raw[sa], raw[sb]
            pa = A["pts"] if ea == 1 else A["pts"][::-1]
            pb = Bs["pts"] if eb == 0 else Bs["pts"][::-1]
            raw[sa] = {"pts": list(pa) + list(pb), "closed": False,
                       "n0": A["n0"] if ea == 1 else A["n1"], "n1": Bs["n1"] if eb == 0 else Bs["n0"]}
            raw[sb] = None
            merged += 1
        total += merged
        if not merged:
            break
    return [s for s in raw if s is not None], total


# ----------------------------------------------------------------------------
# [D][E] ストロークの整形
# ----------------------------------------------------------------------------
def arc_of(xy):
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])


def resample(arr, step=1.0):
    arc = arc_of(arr[:, :2])
    L = arc[-1]
    if L < 1e-6:
        return arr[:1].copy()
    m = max(2, int(round(L / step)) + 1)
    u = np.linspace(0, L, m)
    return np.column_stack([np.interp(u, arc, arr[:, k]) for k in range(arr.shape[1])])


def gauss_1d(v, sigma, closed=False):
    return ndi.gaussian_filter1d(v, sigma, mode="wrap" if closed else "nearest")


def _corner_candidates(xy, r_med, closed, min_deg=58.0):
    n = len(xy)
    k = int(max(5, round(2.2 * r_med + 3)))
    if n < 2 * k + 3:
        return []
    if closed:
        a = xy - np.roll(xy, k, axis=0)
        b = np.roll(xy, -k, axis=0) - xy
        rng = range(n)
    else:
        a = np.zeros_like(xy); b = np.zeros_like(xy)
        a[k:] = xy[k:] - xy[:-k]
        b[:-k] = xy[k:] - xy[:-k]
        rng = range(k, n - k)
    na = np.linalg.norm(a, axis=1) + 1e-9
    nb = np.linalg.norm(b, axis=1) + 1e-9
    cosang = np.clip((a * b).sum(1) / (na * nb), -1, 1)
    ang = np.degrees(np.arccos(cosang))
    if not closed:
        ang[:k] = 0; ang[n - k:] = 0
    out = []
    order = np.argsort(-ang)
    taken = np.zeros(n, bool)
    for i in order:
        if ang[i] < min_deg:
            break
        if taken[i]:
            continue
        out.append(int(i))
        lo, hi = i - k, i + k + 1
        if closed:
            taken[np.arange(lo, hi) % n] = True
        else:
            taken[max(0, lo):hi] = True
    return sorted(out)


def find_corners(xy, r_med, closed, min_deg=58.0):
    """本当の角（尖り）だけを返す。きついカーブは 1 運筆で引けるので分割しない。
    大きい窓で min_deg 以上曲がり、かつ小さい窓でも曲がりが集中している点だけを角とする。"""
    cand = _corner_candidates(xy, r_med, closed, min_deg)
    n = len(xy)
    ks = int(max(3, round(r_med + 2)))
    out = []
    for i in cand:
        best = 0.0
        for j in range(i - 2, i + 3):
            a, b = j - ks, j + ks
            if closed:
                pa, pb, pc = xy[a % n], xy[j % n], xy[b % n]
            elif a < 0 or b >= n:
                continue
            else:
                pa, pb, pc = xy[a], xy[j], xy[b]
            v1, v2 = pb - pa, pc - pb
            den = np.linalg.norm(v1) * np.linalg.norm(v2)
            if den > 1e-9:
                best = max(best, math.degrees(math.acos(float(np.clip(v1 @ v2 / den, -1, 1)))))
        if best >= 0.7 * min_deg:
            out.append(i)
    return out


def catmull_rom_pts(P, closed, per_seg=16):
    """renderer と同じ uniform Catmull-Rom。戻り値: (曲線点列, 各点のセグメント番号)。"""
    n = len(P)
    if n == 2 and not closed:
        t = np.linspace(0, 1, per_seg + 1)[:, None]
        return P[0] + (P[1] - P[0]) * t, np.zeros(per_seg + 1, int)
    if closed:
        ext = np.vstack([P[-1:], P, P[:2]])
        nseg = n
    else:
        ext = np.vstack([P[:1], P, P[-1:]])
        nseg = n - 1
    t = np.linspace(0, 1, per_seg, endpoint=False)[:, None]
    t2, t3 = t * t, t * t * t
    pts, seg = [], []
    for i in range(nseg):
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        c = 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3)
        pts.append(c); seg.append(np.full(per_seg, i))
    pts.append(P[0:1] if closed else P[-1:]); seg.append([nseg - 1])
    return np.vstack(pts), np.concatenate(seg)


def fit_catmull_rom(dense, closed, tol_xy=0.55, tol_r=0.22, max_pts=80):
    """dense (n,3) を誤差 tol 以内で再現する最少の Catmull-Rom 制御点（dense の添字）を返す。"""
    n = len(dense)
    if n <= 2:
        return list(range(n))
    if closed:
        anchors = sorted(set(int(round(k * n / 4)) % n for k in range(4)))
    else:
        anchors = [0, n - 1]
    for _ in range(20):
        P = dense[anchors]
        curve, seg = catmull_rom_pts(P, closed)
        tree = cKDTree(curve[:, :2])
        d, j = tree.query(dense[:, :2])
        rerr = np.abs(curve[j, 2] - dense[:, 2])
        score = np.maximum(d / tol_xy, rerr / tol_r)
        if score.max() <= 1.0 or len(anchors) >= max_pts:
            break
        new = set(anchors)
        bounds = anchors + ([anchors[0] + n] if closed else [])
        for a, b in zip(bounds, bounds[1:]):
            if b - a <= 1:
                continue
            ids = np.arange(a + 1, b) % n
            k = int(np.argmax(score[ids]))
            if score[ids[k]] > 1.0:
                # 誤差最大点よりも区間中央寄りに置くと制御点が安定する
                new.add(int(ids[k]))
        if len(new) == len(anchors):
            break
        anchors = sorted(new)
    return anchors


def nearest_grade(r):
    return min(GRADES, key=lambda g: abs(math.log(g / max(r, 1e-3))))


DIP = 0.85  # 断面の谷とみなす被覆率の上限
RECENTER = 1.0  # 骨格の点を断面の実測へ寄せる量の上限（px）。0 なら寄せない


def soft_radius(xy, cov, B, edt, beta_dist, closed=False):
    """線の半径と中心のずれを、中心線に直交する断面の被覆率の積分から測る（サブピクセル）。
    戻り値: (半径 (n,), 骨格の点を本当の中心へ動かす量 (n,2))

    骨格は画素の格子に乗っているので、線の本当の中心から最大 0.5px ずれ、斜めの線では階段になる。
    断面の両側の縁が測れた点は、縁と縁の真ん中へ寄せる。ベタの輪郭の帯（片側は塗りの中）は、
    外側の縁からちょうど半径ぶん内側へ寄せる。どちらも測れない点（交点など）は動かさない。

    2 値マスクの EDT−0.5 は、偶数幅の線で 0.5px 小さく出るうえ、トーンの上では縁の中間調が
    インクに入らないので細く出る（b02 実測: 白地で直径 −0.5px、濃いトーン上の太線で −3px）。
    断面が隣のインクに繋がる所（交点・ベタの際・並走する線）は測れないので、EDT−0.25 を使う。"""
    xy = np.asarray(xy, float)
    n = len(xy)
    H, W = cov.shape
    xi = np.clip(np.round(xy[:, 0]).astype(int), 0, W - 1)
    yi = np.clip(np.round(xy[:, 1]).astype(int), 0, H - 1)
    e = edt[yi, xi].astype(float)
    # ベタの輪郭の帯では、片側がインクの縁でもう片側は塗りの中。縁までの距離（EDT−0.5）をそのまま半径にする
    base = np.maximum(np.where(beta_dist[yi, xi] <= 0, e - 0.5, e - 0.25), 0.3)
    if n < 5:
        return base, np.zeros((n, 2))
    sx, sy = gauss_1d(xy[:, 0], 2.0, closed), gauss_1d(xy[:, 1], 2.0, closed)
    tx, ty = np.gradient(sx), np.gradient(sy)
    nt = np.hypot(tx, ty)
    ok = nt > 1e-6
    nx, ny = np.where(ok, -ty / np.maximum(nt, 1e-6), 0.0), np.where(ok, tx / np.maximum(nt, 1e-6), 0.0)
    step = 0.5
    offs = np.arange(step, 14.0 + 1e-6, step)
    on_tone = B[yi, xi] < 215
    thr = np.where(on_tone, 0.30, 0.15)
    tail = np.where(on_tone, 0.25, 0.10)  # しきい値より外に残る裾（片側、px）
    c0 = ndi.map_coordinates(cov, [xy[:, 1], xy[:, 0]], order=1, mode="nearest")
    # 薄い細線（中心の被覆率が 0.5 未満）も、白地なら断面で測る。縁のしきい値と裾を、中心の濃さに合わせて下げる。
    # 濃さ半分・幅 1px の線は、積分すると幅 0.5px ほどの黒い線になる（インクの量が同じ）
    faint = (c0 < 0.5) & (c0 >= 0.1) & ~on_tone
    thr = np.where(faint, np.minimum(thr, 0.4 * c0), thr)
    tail = np.where(faint, tail * c0 / 0.5, tail)
    in_beta = beta_dist[yi, xi] <= 0
    half, found, dips = [], [], []
    lim = np.minimum(2.0 * e + 3.5, offs[-1])
    for sgn in (1.0, -1.0):
        qx = xy[:, 0][:, None] + sgn * offs[None] * nx[:, None]
        qy = xy[:, 1][:, None] + sgn * offs[None] * ny[:, None]
        c = ndi.map_coordinates(cov, [qy, qx], order=1, mode="nearest")
        below = c < thr[:, None]
        # 谷: すぐ隣に別のインクがあって、あいだの被覆率がしきい値まで下がりきらない所（ベタの中の細い白抜き、並走する線）。
        # 谷の底を縁にして、あいだの中間調を両側で半分ずつ持つ（白抜きの幅が、白の量と同じになる）
        prev = np.concatenate([c0[:, None], c[:, :-1]], 1)
        nxt = np.maximum(np.concatenate([c[:, 1:], c[:, -1:]], 1), np.concatenate([c[:, 2:], c[:, -1:], c[:, -1:]], 1))
        dip = (c < DIP) & (c <= prev) & (nxt >= c + 0.05) & ~below
        stop = below | dip
        first = np.where(stop.any(1), stop.argmax(1), len(offs))  # 縁を越えた最初の標本
        k = np.minimum(first, len(offs) - 1)
        at_dip = (first < len(offs)) & dip[np.arange(n), k]
        found.append((first < len(offs)) & (offs[k] <= lim))
        dips.append(at_dip)
        inside = np.arange(len(offs))[None] < first[:, None]
        edge = np.where(at_dip, 0.5 * c[np.arange(n), k] * step, tail)
        half.append((c * inside).sum(1) * step + 0.5 * c0 * step + edge)  # 中心から縁まで
    clean = ok & ((c0 >= 0.5) | faint) & (beta_dist[yi, xi] > 2.5) & found[0] & found[1]
    r = np.where(clean, 0.5 * (half[0] + half[1]), base)
    # 並走する線を拾ったときなどの外れ値は EDT の値へ戻す
    bad = np.abs(r - base) > 0.5 * base + 1.2
    r = np.where(bad, base, np.maximum(r, 0.3))
    # トーンの上の細線（インクは芯の 1 画素だけで、中心の被覆率が 0.5 に届かない）。上の測り方では縁が決まらず、
    # EDT の値（半径 0.75）になって太る。被覆率を断面（±3px）で積分してインクの量を測る。トーンの粒のぶんは、
    # 断面の外側（3.5〜5px）の中央値を引く。隣に並ぶ線を拾わないよう、両側のうち低いほうを使う
    thin_tone = ok & on_tone & (e <= 1.0) & (c0 < 0.5) & (beta_dist[yi, xi] > 2.5)
    if thin_tone.any():
        o = np.arange(-5.0, 5.0 + 1e-6, step)
        c = ndi.map_coordinates(cov, [xy[:, 1][:, None] + o[None] * ny[:, None], xy[:, 0][:, None] + o[None] * nx[:, None]],
                                order=1, mode="nearest")
        ground = np.minimum(np.median(c[:, o < -3.2], 1), np.median(c[:, o > 3.2], 1))
        amount = (c[:, np.abs(o) <= 3.0] - ground[:, None]).sum(1) * step
        r = np.where(thin_tone, np.clip(0.5 * amount, 0.3, 1.2), r)
    # 中心のずれ（法線方向、+ は nx,ny の向き）
    off = np.where(clean & ~bad, 0.5 * (half[0] - half[1]), 0.0)
    # 輪郭の帯: 外側（ベタの外へ向かう側）の縁だけを使う。内側は塗りの中で、ふつうは縁が見えない。
    # 細いベタでは内側にも向こう岸の縁が見える。そこでは動かさない（どちらが外か決めにくく、寄せると反対側の白を潰す。
    # b03 の瞳のハイライト）。ただし外側が白抜きの谷なら、内側が見えていても寄せる（白抜きに挟まれた細いベタ）
    side = [ndi.map_coordinates(beta_dist, [xy[:, 1] + q * ny, xy[:, 0] + q * nx], order=1, mode="nearest") for q in (2.0, -2.0)]
    outer0 = side[0] > side[1]
    f_out, f_in = np.where(outer0, found[0], found[1]), np.where(outer0, found[1], found[0])
    d_out = np.where(outer0, dips[0], dips[1])
    one = ok & in_beta & (c0 >= 0.5) & f_out & (~f_in | d_out)
    out = np.where(outer0, half[0], half[1]) - r  # 外側の縁が、いまの縁よりどれだけ外にあるか
    # 白抜きの谷へ寄せるときは、内側の縁（塗りと重なっている側）を動かさずに太らせる。寄せる量が大きく（片側 1px ほど）、
    # 中心だけ動かすと塗りとのあいだに隙間が空く。ふつうの縁では中心を動かすだけ（太らせると、線の端の処理が変わる）
    grow = np.where(one & d_out, 0.5 * np.clip(out, 0.0, 2.0 * RECENTER), 0.0)
    r = r + grow
    off = np.where(one, np.where(outer0, 1.0, -1.0) * (out - grow), off)
    off = gauss_1d(np.clip(off, -RECENTER, RECENTER), 1.0, closed)
    return r, np.column_stack([off * nx, off * ny])


R_SMOOTH = (1.0, 3.0, 4.0, 6.0)  # 線幅を均す弧長 σ(px) = 半径の中央値×[0]＋[1] を [2]〜[3] に収めたもの
MILLI_SWING = 0.35  # 一定幅とみなす太細の差の上限（半径 px）


def shape_radius(arr, kind0, kind1, node_marks, closed):
    """線幅プロファイルの整形。arr[:,2] は EDT 実測（交点付近は膨らんでいる）。"""
    n = len(arr)
    r = arr[:, 2].copy()
    arc = arc_of(arr[:, :2])
    L = arc[-1]
    valid = np.ones(n, bool)
    for s_pos, rv in node_marks:  # 交点の膨らみを無効化
        valid &= np.abs(arc - s_pos) > (rv * 1.15 + 1.0)
    if valid.sum() >= 2:
        r = np.interp(arc, arc[valid], r[valid])
    elif valid.sum() == 1:
        r[:] = r[valid][0]
    # 指針 §1.2: 中間部は緩やかに、小刻みな振動は禁止。入り抜きは端部だけ。
    #   heavy = 強く均した胴体のプロファイル（大きな太細の波だけ残る）
    #   backlash = 不感帯フィルタで、グレードの 1 割未満の揺れを平らにする
    #   ramp  = 端部で実測が heavy より細い分だけを、先端から単調に掛ける（入り抜き）
    light = gauss_1d(r, 2.0, closed)
    # 均す長さは線の太さに比例させる（小刻みな揺れは消し、まつげのような数十 px の本物の太細は残す）
    heavy = gauss_1d(r, float(np.clip(R_SMOOTH[0] * float(np.median(r)) + R_SMOOTH[1], R_SMOOTH[2], R_SMOOTH[3])), closed)
    band = max(0.08, 0.12 * float(np.median(heavy)))
    bl = heavy.copy()
    for i in range(1, n):
        d = heavy[i] - bl[i - 1]
        bl[i] = bl[i - 1] + (d - band if d > band else d + band if d < -band else 0.0)
    bl += float(np.mean(heavy - bl))
    heavy = gauss_1d(bl, 3.0, closed)
    r = heavy
    if not closed and L > 6:
        ratio = np.clip(light / np.maximum(heavy, 1e-3), 0.0, 1.0)
        zone = min(0.3 * L, 40.0)
        for sign in (1, -1):
            d_tip = arc if sign == 1 else (L - arc)
            idx = np.nonzero(d_tip < zone)[0]
            if len(idx) < 2:
                continue
            order = idx if sign == 1 else idx[::-1]
            ramp = np.maximum.accumulate(ratio[order])
            t = d_tip[order] / zone
            ramp = ramp + (1.0 - ramp) * t ** 3
            r[order] = heavy[order] * ramp
    body = r[int(n * 0.15): max(int(n * 0.85), int(n * 0.15) + 1)]
    r_nom = float(np.percentile(body, 80)) if len(body) else float(r.max())
    return r, r_nom, L


def cover_residual(pieces, line, beta, edt, min_gain=0.5, spread=2.5):
    """均した線幅では覆えずに残ったインクを、線の端を延ばし、線幅を局所的に戻して覆う。

    線幅の整形は交点の膨らみを捨て、太細を均す。骨格は角や線端でインクの先まで届かない。細い線では
    それで良いが、太い線では合流部・V 字の先端の黒が数 px の塊で欠けて見える。そこで、いまの線幅で
    描いて残るインクの塊を調べ、
      1. 角・自由端の先に塊があれば、端を進行方向へ延ばす（半径はその点の内接円、先細り）
      2. 最寄りの中心線の半径を「その点の内接円」まで上げる
    内接円はインクの内側なので、はみ出しは増えない。戻り値: (延ばした端の数, 線幅を戻した本数)"""
    H, W = line.shape
    canvas = ndi.binary_dilation(beta, iterations=1).astype(np.uint8)
    f = 16
    for p in pieces:
        for x, y, r in p["arr"]:
            cv2.circle(canvas, (int(round(x * f)), int(round(y * f))), max(1, int(round(r * f))), 1, -1, cv2.LINE_8, 4)
    res = line & ~canvas.astype(bool)
    res = ndi.binary_opening(res, structure=np.ones((2, 2), bool))  # 縁の 1px の筋は対象にしない
    lab, n = ndi.label(res)
    if not n:
        return 0, 0
    area = ndi.sum_labels(res, lab, np.arange(1, n + 1))
    res &= np.isin(lab, np.arange(1, n + 1)[area >= 4])
    ys, xs = np.nonzero(res)
    if not len(ys):
        return 0, 0
    rpix = np.column_stack([xs, ys]).astype(float)
    rtree = cKDTree(rpix)

    def cap_at(q):
        return float(ndi.map_coordinates(edt, [[q[1]], [q[0]]], order=1, mode="nearest")[0]) - 0.4

    n_ext = 0
    for p in pieces:
        if p["closed"]:
            continue
        for end in (0, 1):
            a = p["arr"]
            if p["kinds"][end] not in ("corner", "free") or len(a) < 4:
                continue
            tip = a[0] if end == 0 else a[-1]
            ref = a[min(6, len(a) - 1)] if end == 0 else a[max(len(a) - 7, 0)]
            d = tip[:2] - ref[:2]
            nd = np.linalg.norm(d)
            if nd < 1e-6:
                continue
            d /= nd
            ext, last, r_prev = [], 0, None
            for t in range(1, int(max(4.0, 2.5 * tip[2])) + 1):
                q = tip[:2] + d * t
                xi, yi = int(round(q[0])), int(round(q[1]))
                if not (0 <= xi < W and 0 <= yi < H) or not line[yi, xi]:
                    break
                c = cap_at(q)
                if c < 0.4:
                    break
                r_prev = max(tip[2], c) if r_prev is None else min(r_prev, c)
                ext.append([q[0], q[1], r_prev])
                if rtree.query_ball_point(q, r_prev + 0.3):
                    last = t
            if last:
                add = np.array(ext[:last])
                p["arr"] = np.vstack([add[::-1], a]) if end == 0 else np.vstack([a, add])
                n_ext += 1

    pts = np.vstack([p["arr"][:, :2] for p in pieces])
    start = np.cumsum([0] + [len(p["arr"]) for p in pieces])
    cap = ndi.map_coordinates(edt, [pts[:, 1], pts[:, 0]], order=1, mode="nearest") - 0.4
    dist, j = cKDTree(pts).query(rpix)
    req = np.zeros(len(pts))
    reach = dist <= cap[j] + 0.6
    np.maximum.at(req, j[reach], dist[reach] + 0.4)
    n_up = 0
    for k, p in enumerate(pieces):
        a = p["arr"]
        sl = slice(start[k], start[k + 1])
        bump = np.maximum(np.minimum(req[sl], cap[sl]) - a[:, 2], 0.0)
        if len(a) < 3 or bump.max() < min_gain:
            continue
        bump = gauss_1d(ndi.grey_dilation(bump, size=3), spread, p["closed"])
        a[:, 2] = np.minimum(a[:, 2] + bump, np.maximum(a[:, 2], cap[sl]))
        n_up += 1
    return n_ext, n_up


# ----------------------------------------------------------------------------
# メイン
# ----------------------------------------------------------------------------
R_MIN = 0.3  # 線の半径の下限（px）
SNAP = 1.0   # 輪郭の帯の点を、縁から半径ぶんの位置へ戻す量の上限（px）
SNAP_SMOOTH = 2.5  # 戻す量を、線に沿って均す幅（弧長 σ、px）。小さいほど縁の細かい凹凸まで追い、線の変曲と制御点が増える


def ink_distance(cov):
    """インクの縁（cov が 0.5 の等高線。cov は layers の "solid"）までの距離（px。インクの中で正）と、その勾配の大きさ。2 倍の格子で測る。
    どちらも (2H, 2W) で、画像の点 (x, y) は格子の (2y+0.5, 2x+0.5) に当たる。
    勾配は、縁が片側にだけある所で 1 に近く、両側の縁から同じだけ離れた所（細いベタの芯）で 0 に近い"""
    H, W = cov.shape
    up = cv2.resize(cov, (2 * W, 2 * H), interpolation=cv2.INTER_LINEAR) >= 0.5
    dist = (ndi.distance_transform_edt(up) * 0.5 - 0.25).astype(np.float32)
    gy, gx = np.gradient(cv2.GaussianBlur(dist, (0, 0), 1.5))
    return dist, 2.0 * np.hypot(gy, gx)


def _at2(f, q):
    return ndi.map_coordinates(f, [2.0 * q[:, 1] + 0.5, 2.0 * q[:, 0] + 0.5], order=1, mode="nearest")


def snap_band(a, fe, ink, band, closed):
    """輪郭の帯を通る点を、塗りの縁からちょうど半径ぶん内側へ戻す。a は 1px 間隔の点列 (n, 3)。

    帯の骨格は縁から 1.5px 内側を通るが、均すと曲がりの内側へ縮む。ベタの中の白抜き（白い線、ハイライト）を囲む
    輪は白抜きの側へ縮み、半径はそのままなので、線が白へはみ出す（p1-5 で、帯の点の 37% が 0.3px 以上）。
    合わせる相手は、塗りの縁（滑らかに当てはめた多角形）。画素から測った距離（0.25px 刻み）に合わせると、線が段を拾う
    （同じ均し幅で、輪郭の線の infl100 が 2.9 → 3.3）。
    縁に沿って走る点だけを動かす（縁を横切ってベタへ入ってくる線は、動かすと線の向きに詰まるだけ）。
    両側に縁がある細いベタの芯と、近くに塗りの縁が無い点（塗りにならなかった小さな白抜きのまわり）は動かさない。
    戻しても、当てはめ（許容 0.9〜1.3px）でまた縁へ寄る所は残る。そこは clamp_in_fill が半径を抑える。"""
    if fe is None or len(a) < 3:
        return a
    H, W = band.shape
    m = band[np.clip(np.round(a[:, 1]).astype(int), 0, H - 1), np.clip(np.round(a[:, 0]).astype(int), 0, W - 1)]
    if not m.any():
        return a
    a = a.copy()
    for _ in range(2):
        d, u = fe.query(a[:, :2])
        tx, ty = np.gradient(gauss_1d(a[:, 0], 1.0, closed)), np.gradient(gauss_1d(a[:, 1], 1.0, closed))
        along = np.abs(tx * u[:, 0] + ty * u[:, 1]) < 0.5 * np.maximum(np.hypot(tx, ty), 1e-6)
        ok = m & along & (d > -0.5) & (d < a[:, 2] + 1.5) & (_at2(ink[1], a) > 0.4)
        move = gauss_1d(np.where(ok, np.clip(a[:, 2] - d, -SNAP, SNAP), 0.0), SNAP_SMOOTH, closed)
        a[:, :2] += move[:, None] * u
    return a


def clamp_in_fill(strokes, fills, fe, ink, shape):
    """塗りの中を通る線（ベタの輪郭の線、ベタへ入っていく線）の半径を、インクの縁までの距離に抑える。

    ベタの形は塗りが決める（塗りの縁はインクの縁にある）。輪郭の線は塗りの下にあるので、細くなっても絵は変わらないが、
    縁より外へはみ出すと、ベタの中の白い線やハイライトを覆う。線は滑らかに当てはめるので、縁の凹凸や尖った先では
    中心が縁へ寄り、もとの半径（およそ 1.3px）のままでは白へはみ出す（snap_band で中心を戻した後でも、p1-5 で 3 割の点が 0.3px 以上）。
    抑えた後の輪郭の線は、所々で細くなる（p1-5 で、半径の中央値 1.3 → 1.0）。"""
    if not fills:
        return
    H, W = shape
    inside = longfit.raster(fills, (H, W), ss=2) >= 0.5
    for s in strokes:
        if s["tag"] not in ("line", "beta_edge") or len(s["points"]) < 2:
            continue
        P = np.array([[p["x"], p["y"], p["r"]] for p in s["points"]], float)
        C = longfit.csp_samples(P, bool(s["closed"]), step=0.5)
        xi = np.clip(np.round(C[:, 0]).astype(int), 0, W - 1)
        yi = np.clip(np.round(C[:, 1]).astype(int), 0, H - 1)
        m = inside[yi, xi]
        if not m.any():
            continue
        # 縁までの距離は、塗りの縁からと、インクの縁からの大きいほう。ベタへ入ってくる線は、塗りの縁を横切る所で
        # 塗りの縁からの距離が 0 になるが、インクの縁（線自身の縁）からは半径ぶん離れている
        fd, idist = fe.query(C[:, :2])[0], _at2(ink[0], C)
        d = np.maximum(fd, idist)
        if s["tag"] == "beta_edge":
            # 輪郭の線が塗りの外へ出る所も抑える。小さな白抜きを囲む輪は、滑らかな輪として当てはめるので、白抜きの尖った先を
            # 横切る（中心が白の上を通る）。塗りの中だけを見ていると、そこは元の半径のまま白を覆う。
            # 塗りの縁の近く（3px 以内）で塗りの外にある標本は、インクの縁までの距離に抑える（白の上なら下限の細さになる）。
            # インクの縁までの距離は 0.25px 刻みなので、そのぶんは許す（ベタから出ていく線の続きを細らせない）
            out = ~m & (fd > -3.0)
            d = np.where(out, idist + 0.25, d)
            m = m | out
        d = d[m]
        # 標本ごとの上限を、いちばん近い制御点に持たせる
        own = cKDTree(P[:, :2]).query(C[m, :2])[1]
        lim = np.full(len(P), np.inf)
        np.minimum.at(lim, own, np.maximum(d, R_MIN))
        if not (lim < P[:, 2]).any():
            continue
        R = np.minimum(P[:, 2], lim)
        if len(R) >= 3:
            # 抑えた半径は、縁の凹凸に沿って 1 点ごとに上下する（線幅振動の警告が 3 倍になった）。塗りの中の点に限って、
            # 1 点だけの山を前後の点の高さまで下げる。下げるだけなので縁は越えず、下は塗りなので絵も変わらない
            mode = "wrap" if s["closed"] else "nearest"
            flat = ndi.maximum_filter1d(ndi.minimum_filter1d(R, 3, mode=mode), 3, mode=mode)
            R = np.where(np.isfinite(lim), np.minimum(R, flat), R)
        for p, r, v in zip(s["points"], P[:, 2], R):
            if v < r:
                p["r"] = round(float(v), 2)


def trace(gray: np.ndarray, verbose=True, profile="recall"):
    t0 = time.time()
    H, W = gray.shape
    Lr = separate_layers(gray, profile=profile)
    beta, edt_ink = Lr["beta"], Lr["edt"]
    # ベタの輪郭は線でもある。ベタは内側だけをくり抜き、縁の帯を線のインクに残して一緒に細線化する
    beta_in = betafit.beta_inner(beta)
    line = Lr["ink"] & ~beta_in
    beta_lab, _ = ndi.label(beta)

    skel = skeletonize(line)
    nodes, edges, loops = build_graph(skel)
    nodes, edges = simplify_graph(nodes, edges, edt_ink)
    raw, inc = pair_and_chain(nodes, edges, edt_ink, max_dev_deg=45.0)
    for lp in loops:
        raw.append({"pts": lp, "n0": -1, "n1": -1, "closed": True})
    deg = [len(v) for v in inc]
    raw, n_bridged = bridge_gaps(raw, deg, Lr["g_s"], Lr["B"])
    if verbose:
        print(f"  graph: {len(nodes)} nodes, {len(edges)} edges -> {len(raw)} raw strokes, "
              f"{n_bridged} gaps bridged ({time.time()-t0:.1f}s)")

    beta_near = ndi.binary_dilation(beta_in, iterations=3)
    beta_dist = ndi.distance_transform_edt(~beta) if beta.any() else np.full(beta.shape, 1e9)
    junc_pos = np.array([nd["pos"] for nd in nodes]) if nodes else np.zeros((0, 2))
    junc_ids = [i for i in range(len(nodes)) if deg[i] >= 3]
    junc_tree = cKDTree(junc_pos[junc_ids]) if junc_ids else None

    def edt_at(x, y):
        return float(edt_ink[min(H - 1, max(0, int(round(y)))), min(W - 1, max(0, int(round(x))))])

    def end_kind(nid, x, y):
        if nid >= 0 and deg[nid] >= 3:
            return "junction"
        if x < 3 or y < 3 or x > W - 4 or y > H - 4:
            return "border"
        if beta_near[min(H - 1, max(0, int(round(y)))), min(W - 1, max(0, int(round(x))))]:
            return "beta"
        return "free"

    pieces = []  # dict(arr(n,3) dense, closed, kinds[2], nodes[2])
    for s in raw:
        xy = np.asarray(s["pts"], float)
        if len(xy) < 2:
            continue
        r, shift = soft_radius(xy, Lr["cov"], Lr["Bw"], edt_ink, beta_dist, bool(s["closed"]))
        arr = resample(np.column_stack([xy + shift, r]), 1.0)
        if len(arr) < 2:
            continue
        closed = bool(s["closed"])
        # 階段ノイズを軽く均してから角を探す
        sm = arr.copy()
        if len(arr) >= 5:
            sm[:, 0] = gauss_1d(arr[:, 0], 1.3, closed)
            sm[:, 1] = gauss_1d(arr[:, 1], 1.3, closed)
            if not closed:
                sm[0, :2], sm[-1, :2] = arr[0, :2], arr[-1, :2]
        k0 = "loop" if closed else end_kind(s["n0"], *xy[0])
        k1 = "loop" if closed else end_kind(s["n1"], *xy[-1])
        r_med = float(np.median(sm[:, 2]))
        corners = find_corners(sm[:, :2], r_med, closed)
        if closed and corners:
            sm = np.roll(sm, -corners[0], axis=0)
            corners = [c - corners[0] for c in corners[1:]]
            sm = np.vstack([sm, sm[:1]])
            closed = False
            k0 = k1 = "corner"
        cuts = [0] + corners + [len(sm) - 1]
        for a, b in zip(cuts, cuts[1:]):
            if b - a < 1:
                continue
            pieces.append({
                "arr": sm[a:b + 1].copy(), "closed": closed and len(cuts) == 2,
                "kinds": [k0 if a == 0 else "corner", k1 if b == len(sm) - 1 else "corner"],
                "nodes": [s["n0"] if a == 0 else -1, s["n1"] if b == len(sm) - 1 else -1],
            })

    # 平滑化・線幅整形
    out = []
    for p in pieces:
        arr = longfit.smooth_xy(p["arr"], p["closed"], float(np.median(p["arr"][:, 2])))
        arc = arc_of(arr[:, :2])
        L = arc[-1]
        marks = []
        if junc_tree is not None and len(arr) > 2:
            # ストローク上にある交点（通過・端点とも）の弧長位置と半径
            dists, jj = junc_tree.query(arr[:, :2], distance_upper_bound=2.5)
            for j in set(int(v) for v in jj[np.isfinite(dists)]):
                i = int(np.argmin(np.where(jj == j, dists, np.inf)))
                jx, jy = junc_pos[junc_ids[j]]
                marks.append((arc[i], edt_at(jx, jy)))
        r, r_nom, L = shape_radius(arr, p["kinds"][0], p["kinds"][1], marks, p["closed"])
        arr[:, 2] = r
        out.append({**p, "arr": arr, "r_nom": r_nom, "len": L})

    # 微小片の除去（点は残す: 孤立していて自由端どうし）
    kept = []
    for p in out:
        L, k = p["len"], p["kinds"]
        if L < 2.0 and not (k[0] == "free" and k[1] == "free"):
            continue
        if L < max(3.0, 1.6 * p["r_nom"]) and "corner" in k:
            continue
        kept.append(p)
    out = kept

    out = longfit.merge_pass(out, Lr["ink"], verbose=verbose)

    # [F] 衝突端のスナップ: 交点で止まる端を、通過する相手ストロークの中心線へ
    all_pts, owner = [], []
    for si, p in enumerate(out):
        a = p["arr"]
        m = len(a)
        inner = np.ones(m, bool)
        if not p["closed"]:
            arc = arc_of(a[:, :2])
            inner = (arc > 3.0) & (arc < arc[-1] - 3.0)
        all_pts.append(a[inner, :2]); owner.append(np.full(int(inner.sum()), si))
    if all_pts:
        all_pts = np.vstack(all_pts); owner = np.concatenate(owner)
        tree = cKDTree(all_pts) if len(all_pts) else None
    else:
        tree = None
    for si, p in enumerate(out):
        if p["closed"]:
            continue
        a = p["arr"]
        for end in (0, 1):
            if p["kinds"][end] != "junction" or tree is None:
                continue
            e = a[0] if end == 0 else a[-1]
            rv = edt_at(e[0], e[1])
            cand = tree.query_ball_point(e[:2], rv + 2.5)
            cand = [c for c in cand if owner[c] != si]
            if not cand:
                continue
            c = min(cand, key=lambda c: np.hypot(*(all_pts[c] - e[:2])))
            anchor = all_pts[c]
            arc = arc_of(a[:, :2])
            trim = min(rv * 0.9 + 0.5, arc[-1] * 0.35)
            if end == 0:
                keep = arc > trim
                first = a[keep][0].copy() if keep.any() else a[-1].copy()
                head = np.array([[anchor[0], anchor[1], first[2]]])
                a = np.vstack([head, a[keep]]) if keep.any() else np.vstack([head, a[-1:]])
            else:
                keep = arc < arc[-1] - trim
                last = a[keep][-1].copy() if keep.any() else a[0].copy()
                tail = np.array([[anchor[0], anchor[1], last[2]]])
                a = np.vstack([a[keep], tail]) if keep.any() else np.vstack([a[:1], tail])
        p["arr"] = resample(a, 1.0) if len(a) >= 2 else a

    n_ext, n_up = cover_residual(out, line, beta_in, edt_ink)
    if verbose:
        print(f"  cover_residual: {n_ext} ends extended, width restored on {n_up} strokes")

    # グレード・ペン種・自由端の入り抜き
    # ベタの塗りを先に作る。輪郭の帯を通る線は、塗りの縁に合わせる
    import sys as _sys
    fills = betafit.fill_strokes(Lr["solid"], beta, beta_in, beta_lab, _sys.modules[__name__], verbose=verbose)
    fe = betafit.FillEdge(fills) if fills else None
    ink_d = ink_distance(Lr["solid"])
    band = beta & beta_near
    strokes = []
    for p in out:
        a = p["arr"]
        if len(a) < 2:
            continue
        n = len(a)
        r = a[:, 2]
        r_nom = max(p["r_nom"], 0.3)
        grade = nearest_grade(r_nom)
        ends = []
        for end in (0, 1):
            k = p["kinds"][end]
            if k == "free":
                r_end = r[0] if end == 0 else r[-1]
                k = "taper" if (r_end < 0.62 * r_nom and p["len"] > 4 * r_nom) else "stop"
            ends.append(k)
        # 線幅は実測のまま保つ。grade は「どの太さのペンか」のラベルで、半径をそこへ寄せることはしない
        body = r[int(n * 0.2): max(int(n * 0.8), int(n * 0.2) + 1)]
        # 一定幅とみなすのは、太細の差が小さいときだけ（比で 22% 未満、かつ半径で 0.35px 未満）
        swing = float(np.percentile(body, 90) - np.percentile(body, 10))
        spread = swing / max(np.median(body), 1e-3)
        pen = "milli" if (spread < 0.22 and swing < MILLI_SWING and "taper" not in ends) else "gpen"
        if pen == "milli":
            r = np.full(n, float(np.median(body)))
        r = np.maximum(r, 0.3)
        a = np.column_stack([a[:, :2], r])
        # 入り抜きの先端まで伸ばす（骨格は線端の手前で止まるため）
        for end in (0, 1):
            if ends[end] != "taper" or n < 4:
                continue
            tip = a[0] if end == 0 else a[-1]
            ref = a[min(5, n - 1)] if end == 0 else a[max(n - 6, 0)]
            d = tip[:2] - ref[:2]
            nd = np.linalg.norm(d)
            if nd < 1e-6:
                continue
            ext = max(1.0, min(tip[2] + 0.5, 3.0))
            newp = np.array([[tip[0] + d[0] / nd * ext, tip[1] + d[1] / nd * ext, 0.3]])
            a = np.vstack([newp, a]) if end == 0 else np.vstack([a, newp])
        a = snap_band(a, fe, ink_d, band, p["closed"])
        a[:, 0] = np.clip(a[:, 0], 0, W - 1)
        a[:, 1] = np.clip(a[:, 1], 0, H - 1)
        tol_xy, tol_r = longfit.fit_tolerances(grade)
        a = longfit.soften_r(a, p["closed"])
        ctrl = None if p["closed"] else longfit.fit_cr_lsq(a, tol_xy, tol_r)
        if ctrl is None:
            ctrl = a[fit_catmull_rom(a, p["closed"], tol_xy=tol_xy, tol_r=tol_r)]
        s = {
            "closed": bool(p["closed"]), "tag": "line", "pen": pen, "grade": grade, "ends": ends,
            "len": round(float(p["len"]), 1),
            "points": [{"x": round(float(q[0]), 2), "y": round(float(q[1]), 2), "r": round(float(q[2]), 2)} for q in ctrl],
        }
        # 長さの半分以上がベタの輪郭の帯を通る線は、輪郭の線として印を付ける（扱いは線と同じ）
        g = beta_lab[np.round(a[:, 1]).astype(int), np.round(a[:, 0]).astype(int)]
        if (g > 0).mean() >= 0.5:
            s.update({"tag": "beta_edge", "beta_group": int(np.bincount(g[g > 0]).argmax())})
        strokes.append(s)

    strokes, _ = longfit.prune_redundant(strokes, beta_in, verbose=verbose)

    # [G] ベタの塗りは、上で先に作ってある
    clamp_in_fill(strokes, fills, fe, ink_d, (H, W))
    # 線・ベタの輪郭・塗りを実際に描いたときに残るインクの塊（インク溜まり、合流部の股、付け根の隅）を、重ね書きで補う
    drawn = longfit.raster(strokes + fills, (H, W))
    canvas = drawn >= 0.5
    # 線にならなかった小さな点。薄い細線は被覆率 0.5 に届かないので、「少しでも描かれた」で判定する
    dots = longfit.dot_strokes(drawn > 0.05, Lr["ink"], Lr["cov_dot"], verbose=verbose)
    if dots:
        strokes += dots
        canvas |= longfit.raster(dots, (H, W)) >= 0.5
    strokes += longfit.overdraw_details(canvas, Lr["ink"], verbose=verbose)
    # トーンの縁に描かれた縁取り線
    rims, Lr["tone_rim"] = rim_tone_edges(Lr, gray)
    strokes += rims
    n_line = sum(1 for s in strokes if s["tag"] == "line")
    n_detail = sum(1 for s in strokes if s["tag"] == "detail")
    n_edge = sum(1 for s in strokes if s["tag"] == "beta_edge")
    strokes += fills

    for i, s in enumerate(strokes):
        s["id"] = i
    doc = {
        "format": "variable-radius-strokes", "version": 1,
        "image": {"filename": "input.png", "width": W, "height": H},
        "geometry": {
            "coordinate_unit": "pixel", "pixel_center": "(0,0) is center of upper-left pixel",
            "radius_unit": "pixel",
            "radius_definition": "v3 deterministic trace: width measured from the cross-section ink coverage (sub-pixel), junction-corrected, smoothed; grade is a label only",
            "curve_interpolation": "catmull-rom",
        },
        "stats": {"profile": profile, "stroke_count": len(strokes), "line_strokes": n_line, "beta_edges": n_edge, "details": n_detail, "tone_edges": len(rims), "beta_contours": len(fills),
                  "exported_points": sum(len(s["points"]) for s in strokes)},
        "strokes": strokes,
    }
    if verbose:
        npts = doc["stats"]["exported_points"]
        print(f"  strokes: {n_line} lines + {n_edge} beta outlines + {n_detail} details + {len(rims)} tone edges + {len(fills)} beta fills, {npts} pts "
              f"(avg {npts/max(len(strokes),1):.1f}/stroke) in {time.time()-t0:.1f}s")
    return doc, Lr


def _tone_edge_paths(Lr, min_len, ink_dist, tone=None):
    """トーン境界のうち、インク線が引かれていない部分を、1px 刻みの点列で返す: [(xy (n,2), closed, 長さ)]。
    tone を渡さないときの境界は「背景レベルが 228 を切る所」で、実際のトーンの縁より数 px 外側を通る。"""
    B, ink = Lr["B"], Lr["ink"]
    H, W = ink.shape
    if tone is None:
        tone = ndi.binary_opening(B < 228, iterations=2)
    edge = tone & ~ndi.binary_erosion(tone)
    edge &= ndi.distance_transform_edt(~ink) > ink_dist
    if "tone_rim" in Lr:
        edge &= ~Lr["tone_rim"]  # 縁取り線として既に出した境界
    edge[:3, :] = edge[-3:, :] = False
    edge[:, :3] = edge[:, -3:] = False
    nodes, edges, loops = build_graph(skeletonize(edge))
    raw, _ = pair_and_chain(nodes, edges, np.ones((H, W)), max_dev_deg=50.0)
    for lp in loops:
        raw.append({"pts": lp, "closed": True})
    out = []
    for s in raw:
        xy = np.asarray(s["pts"], float)
        if len(xy) < 8:
            continue
        closed = bool(s["closed"])
        if closed:
            xy = np.vstack([xy, xy[:1]])
        arr = resample(np.column_stack([xy, np.zeros(len(xy))]), 1.0)[:, :2]
        L = arc_of(arr)[-1]
        if L < min_len:
            continue
        if closed:
            arr = arr[:-1]
        out.append((np.column_stack([gauss_1d(arr[:, 0], 2.0, closed), gauss_1d(arr[:, 1], 2.0, closed)]), closed, float(L)))
    return out


def texture_candidates(doc, Lr, max_len=30.0, min_count=12, reach=8, attach_len=50.0):
    """地を問わずに拾った短い線のまとまりを、「質感として落とすか要判断」の候補として出す。

    レイヤ分離は、地を問わずに細線を拾う（layers.separate_layers の profile="recall"）。検出漏れを避けるためで、網点・砂目・織り目の
    トーンでは粒が並んだ筋も短い線になる。描かれた線（影の中の畳の目、トーンの上のしわ、短いハッチング）と形では
    見分けられないので、近くに集まっているものをまとめて judge に見せ、まとまり単位で落とすかどうかを選ばせる。
    対象は、その段で初めてインクになった画素に沿っていて、max_len より短い線。長い線は候補にしない（落とせない）。
    線どうしが reach の 2 倍以内にあれば同じまとまりとし、min_count 本以上のまとまりだけを候補にする。
    まとまりの範囲の中にある attach_len 未満の線も、同じまとまりに入れる（粒の筋が 30〜50px に繋がったもの。
    まとまりを作るほうの上限を上げると、影の中の畳の目のような描かれた線が、それだけでまとまりになってしまう）。"""
    added = ndi.binary_dilation(Lr["added"], iterations=2)
    H, W = added.shape
    mark = np.zeros((H, W), np.uint8)
    picks, longer = [], []
    for s in doc["strokes"]:
        if s["tag"] not in ("line", "detail") or s.get("len", 1e9) >= attach_len or len(s["points"]) < 2:
            continue
        P = np.array([[p["x"], p["y"], p["r"]] for p in s["points"]], float)
        C, _ = catmull_rom_pts(P, s["closed"], per_seg=6)
        xi = np.clip(np.round(C[:, 0]).astype(int), 0, W - 1)
        yi = np.clip(np.round(C[:, 1]).astype(int), 0, H - 1)
        if added[yi, xi].mean() < 0.6:
            continue
        if s["len"] >= max_len:
            longer.append((s["id"], C[:, :2].mean(0), xi, yi))
            continue
        mark[yi, xi] = 1
        picks.append((s["id"], C[:, :2].mean(0), xi[0], yi[0]))
    k = 2 * reach + 1
    lab, _ = ndi.label(cv2.dilate(mark, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0)
    groups = {}
    for sid, c, x, y in picks:
        groups.setdefault(int(lab[y, x]), []).append((sid, c))
    groups = {k: v for k, v in groups.items() if len(v) >= min_count}
    for sid, c, xi, yi in longer:
        ids = lab[yi, xi]
        k = int(np.bincount(ids).argmax())
        if k in groups and (ids == k).mean() >= 0.8:
            groups[k].append((sid, c))
    out = []
    for v in groups.values():
        c = np.array([q[1] for q in v])
        at = c[int(np.argmin(np.hypot(*(c - c.mean(0)).T)))]  # ラベルを置く位置: 重心にいちばん近い線の上
        out.append({"count": len(v), "stroke_ids": [int(q[0]) for q in v], "at": [round(float(at[0]), 1), round(float(at[1]), 1)],
                    "bbox": [round(float(t), 1) for t in (*c.min(0), *c.max(0))]})
    out.sort(key=lambda g: -g["count"])
    for i, g in enumerate(out):
        g["gid"] = i + 1
    return out


def candidates(doc, Lr):
    """judge に選ばせる候補（candidates.json の中身）"""
    return {"tone_edges": tone_edge_candidates(Lr), "textures": texture_candidates(doc, Lr)}


def tone_edge_candidates(Lr, min_len=36.0):
    """トーン境界のうち、インク線が引かれていない部分を「線にするか要判断」の候補として出す。
    （髪のハイライト、影の形など。指針 §2.0: 構造に対応する境界だけを線にする → judge が選ぶ）
    縁取り線が描かれている境界は trace が線にしているので（rim_tone_edges）、ここには出ない。"""
    out = []
    for xy, closed, L in _tone_edge_paths(Lr, min_len, 4.5):
        arr = np.column_stack([xy, np.full(len(xy), 0.65)])
        idx = fit_catmull_rom(arr, closed, tol_xy=0.8)
        out.append({"closed": closed, "tag": "tone_edge", "pen": "milli", "grade": 0.65,
                    "ends": ["loop", "loop"] if closed else ["stop", "stop"], "len": round(float(L), 1),
                    "points": [{"x": round(float(arr[i, 0]), 2), "y": round(float(arr[i, 1]), 2), "r": 0.65} for i in idx]})
    out.sort(key=lambda s: -s["len"])
    for i, s in enumerate(out):
        s["cid"] = i + 1
    return out


RIM_R = 0.45  # 縁取り線の半径（px）
RIM_HOLE = 120  # これより小さい白い粒（画素数）の縁は、トーンの境界とみなさない
RIM_CONT = 0.9  # 縁取り線とみなすのに要る、谷が途切れずに暗い割合


def rim_tone_edges(Lr, g, min_len=16.0, depth=12.0):
    """トーンの縁に沿って描かれた細い縁取り線（トーンの内部より一段暗い、幅 1〜2px の線）を、線ストロークにする。

    縁取りはトーンの粒と同じくらいの暗さで、画素ごとには粒と区別できない。境界に沿って濃さを均すと
    （弧長 σ=6px）、粒は平均の濃さに均され、縁取りだけが断面の谷として残る（b03 の着物の柄: 白 233、谷 120、内部 150）。
    谷が内部より depth 以上暗く、外側が白地である区間を、谷の位置へ寄せて出す（そこから続く区間は、半分の暗さまで採る）。縁取りの無い境界は judge の候補に残る。
    均す前の濃さでも谷が途切れずに暗い区間（RIM_CONT 以上）だけを採り、トーンの中の小さな白い粒の縁は境界とみなさない。
    境界は、インクでない画素を狭く均した濃さ（σ=2px）が 215 を切る所から取る（背景レベル B の境界は、縁から数 px 外を通り、
    インクの線の近くでは使えない）。
    戻り値: (ストロークのリスト, 出した線の近傍マスク)"""
    ink = Lr["ink"]
    H, W = ink.shape
    g = np.asarray(g, np.float32)
    g_t = cv2.GaussianBlur(g, (0, 0), 1.6)
    near_ink = ndi.binary_dilation(ink, structure=np.ones((3, 3), bool))
    free = (~ndi.binary_dilation(ink, iterations=2)).astype(np.float32)
    ws = cv2.GaussianBlur(free, (0, 0), 2.0)
    Mf = np.where(ws > 0.05, cv2.GaussianBlur(g_t * free, (0, 0), 2.0) / np.maximum(ws, 1e-6), 255.0)
    tone = ndi.binary_opening((Mf < 215) & (Mf >= 60), iterations=2)
    # トーンの中の小さな白い粒（砂目のトーンの白抜き）は、トーンの一部とみなす。その縁は境界ではない
    hlab, hn = ndi.label(~tone)
    if hn:
        tone |= np.isin(hlab, np.arange(1, hn + 1)[ndi.sum_labels(~tone, hlab, np.arange(1, hn + 1)) < RIM_HOLE])
    ds = np.arange(-6.5, 11.01, 0.5)
    lo, hi = int(np.searchsorted(ds, -2.5)), int(np.searchsorted(ds, 4.0)) + 1
    out = []
    mask = np.zeros((H, W), np.uint8)

    def on_ink(q):
        return near_ink[int(np.clip(round(q[1]), 0, H - 1)), int(np.clip(round(q[0]), 0, W - 1))]

    for xy, closed, _ in _tone_edge_paths(Lr, min_len, 1.5, tone):
        n = len(xy)
        tx, ty = np.gradient(xy[:, 0]), np.gradient(xy[:, 1])
        nt = np.maximum(np.hypot(tx, ty), 1e-6)
        nx, ny = -ty / nt, tx / nt
        side = [ndi.map_coordinates(g_t, [xy[:, 1] + q * ny, xy[:, 0] + q * nx], order=1, mode="nearest").mean() for q in (4.0, -4.0)]
        if side[1] < side[0]:
            nx, ny = -nx, -ny  # +d をトーンの内側にする
        prof = ndi.map_coordinates(g, [xy[:, 1][:, None] + ds[None] * ny[:, None], xy[:, 0][:, None] + ds[None] * nx[:, None]],
                                   order=1, mode="nearest")
        sm = ndi.gaussian_filter1d(prof, 6.0, axis=0, mode="wrap" if closed else "nearest")
        k = lo + sm[:, lo:hi].argmin(1)
        k = np.round(ndi.median_filter(k.astype(float), size=9, mode="wrap" if closed else "nearest")).astype(int)
        ar = np.arange(n)
        dip = sm[ar, k]
        cs = np.concatenate([np.zeros((n, 1)), np.cumsum(sm, axis=1)], axis=1)
        inner = (cs[ar, k + 11] - cs[ar, k + 5]) / 6.0  # 谷から 2.5〜5px 内側
        outer = (cs[ar, k - 3] - cs[ar, k - 8]) / 5.0  # 谷から 2〜4px 外側
        d = gauss_1d(ds[k], 3.0, closed)
        px, py = xy[:, 0] + d * nx, xy[:, 1] + d * ny
        hit = near_ink[np.clip(np.round(py).astype(int), 0, H - 1), np.clip(np.round(px).astype(int), 0, W - 1)]
        base = (outer >= 215) & (inner >= 60) & ~hit
        strong = base & (inner - dip >= depth)
        # 描かれた縁取り線は、均す前の濃さでも谷が途切れない。砂目や網点のトーンの縁では、粒がたまたま並んだ所が
        # 均した断面では谷に見えるが、粒と粒のあいだは白い（実測: 描かれた縁取りは 0.92〜0.99、粒の並びは 0.54〜0.90）
        raw_dip = np.minimum(np.minimum(prof[ar, k - 1], prof[ar, k]), prof[ar, k + 1])  # 均す前の谷（±0.5px の最小）
        cont = raw_dip <= inner - 0.5 * depth
        ok = base & (inner - dip >= 0.5 * depth)  # 弱い区間は、強い区間から続いているときだけ採る
        if closed and ok.all() and strong.any():
            runs = [(0, n, True)]
        else:
            if closed:  # 途切れ目が先頭に来るよう回す
                sh = int(np.argmin(ok))
                ok, strong, px, py, cont = (np.roll(a_, -sh) for a_ in (ok, strong, px, py, cont))
            lab, m = ndi.label(ndi.binary_closing(np.pad(ok, 3), structure=np.ones(5, bool))[3:-3])
            runs = [(int(np.nonzero(lab == j)[0][0]), int(np.nonzero(lab == j)[0][-1]) + 1, False)
                    for j in range(1, m + 1) if strong[lab == j].any()]
        for i0, i1, cl in runs:
            p = np.column_stack([gauss_1d(px[i0:i1], 2.0, cl), gauss_1d(py[i0:i1], 2.0, cl)])
            if len(p) < 8 or arc_of(p)[-1] < min_len:
                continue
            if cont[i0:i1].mean() < RIM_CONT:
                continue
            ends = ["loop", "loop"] if cl else ["stop", "stop"]
            if not cl:  # 端のすぐ先にインクの線があれば、そこまで延ばす
                for e in (0, 1):
                    q0, q1 = (p[0], p[min(4, len(p) - 1)]) if e == 0 else (p[-1], p[max(len(p) - 5, 0)])
                    u = (q0 - q1) / max(float(np.hypot(*(q0 - q1))), 1e-6)
                    ext = [q0 + t * u for t in range(1, 7)]
                    t_hit = next((t for t, q in enumerate(ext) if on_ink(q)), None)
                    if t_hit is not None:
                        add = np.array(ext[:t_hit + 1])
                        p = np.vstack([add[::-1], p]) if e == 0 else np.vstack([p, add])
                        ends[e] = "junction"
            arr = np.column_stack([p, np.full(len(p), RIM_R)])
            idx = fit_catmull_rom(arr, cl, tol_xy=0.6)
            out.append({"closed": cl, "tag": "tone_edge", "pen": "milli", "grade": nearest_grade(RIM_R), "ends": ends,
                        "len": round(float(arc_of(p)[-1]), 1),
                        "points": [{"x": round(float(arr[i, 0]), 2), "y": round(float(arr[i, 1]), 2), "r": RIM_R} for i in idx]})
            cv2.polylines(mask, [np.round(p).astype(np.int32).reshape(-1, 1, 2)], cl, 1)
    return out, ndi.binary_dilation(mask > 0, iterations=9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--profile", choices=list(PROFILES), default="recall")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    gray = np.asarray(Image.open(a.image).convert("L"))
    doc, Lr = trace(gray, profile=a.profile)
    doc["image"].update({"filename": Path(a.image).name, "source": str(Path(a.image).resolve())})
    (out / "strokes.json").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    import export_clip
    print("  clip:", out / "strokes.clip", export_clip.export(doc, out / "strokes.clip", a.image))
    Image.fromarray(layer_preview(Lr)).save(out / "layers.png")
    cands = candidates(doc, Lr)
    (out / "candidates.json").write_text(json.dumps(cands, ensure_ascii=False), encoding="utf-8")
    print(f"  tone-edge candidates: {len(cands['tone_edges'])}, texture groups: {len(cands['textures'])} "
          f"({sum(g['count'] for g in cands['textures'])} strokes)")


if __name__ == "__main__":
    main()
