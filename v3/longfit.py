#!/usr/bin/env python3
"""長く滑らかなストロークを優先する段（v3 トレーサから呼ばれる）。

考え方:
  * 画素が一致していても、人が 1 本と解釈する線が細切れなら失敗。
  * まず「長く滑らかなスプライン 1 本」で説明できる所を 1 本にする（merge_pass）。
    統合は必ず当てはめで検証する: 1 本の滑らかな曲線が両方の片を許容誤差内で通るときだけ採用。
  * 長い線から順に置いていき、既に説明済みのインクしか担わない短片は捨てる（prune_redundant）。
  * それでも説明できずに残ったインクだけを、重ね書きの小さなストロークで補う（overdraw_details）。
"""
from __future__ import annotations

import math

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import splev, splprep
from scipy.spatial import cKDTree

MERGEABLE = {"junction", "corner"}  # アルゴリズムが切った端（画像が切った端＝taper/stop は繋がない）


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


XY_SIGMA = (0.1, 1.3)  # 中心線を均す強さ（RMS px）: 半径に対する増分, 上限
XY_KEEP = 4.0  # 中心線の均しで失った形のうち、弧長方向にこの幅 σ(px) より緩やかな成分は元へ戻す


def smooth_xy(arr, closed, r=1.0):
    """1px 間隔の点列を滑らかなスプラインに引き直す。

    平滑化スプラインの許容は全体の RMS（σ）なので、長い線では一部だけが 2px ずれても通ってしまう
    （b02: 細い髪の線が太いまつげへ続く所で、中心線がまつげの芯から 2px 外れ、片側が欠けて見えた）。
    そこで、均しで動かした量のうち「弧長方向にゆっくり変わる成分」（＝骨格の階段ではなく、形そのもののずれ）を
    戻す。階段のような細かな揺れは平均すると 0 なので戻らない。"""
    n = len(arr)
    L = arc_of(arr[:, :2])[-1]
    if n < 6 or L < 8:
        return arr
    sigma = float(np.clip(0.9 + XY_SIGMA[0] * r, 0.9, XY_SIGMA[1])) * (1.0 if L > 50 else 0.7)
    try:
        if closed:
            tck, _ = splprep([arr[:, 0], arr[:, 1]], s=n * sigma * sigma, k=3, per=True)
        else:
            w = np.ones(n)
            w[0] = w[-1] = 6.0
            tck, _ = splprep([arr[:, 0], arr[:, 1]], w=w, s=n * sigma * sigma, k=3)
        sx, sy = splev(np.linspace(0, 1, n), tck)
        mode = "wrap" if closed else "nearest"
        dx = ndi.gaussian_filter1d(arr[:, 0] - sx, XY_KEEP, mode=mode)
        dy = ndi.gaussian_filter1d(arr[:, 1] - sy, XY_KEEP, mode=mode)
        out = arr.copy()
        out[:, 0], out[:, 1] = sx + dx, sy + dy
        if not closed:
            out[0, :2], out[-1, :2] = arr[0, :2], arr[-1, :2]
        return out
    except Exception:
        return arr


def join_local(Aa, Ba, rr, trim=None):
    """A の末尾と B の先頭を、継ぎ目の近くだけ作り直して 1 本にする。離れた部分は元の形のまま。

    全体を平滑化し直すと、継ぎ目から遠い場所の形まで動いてしまう（長い線ほど許容が 1 か所に集まる）。
    ここでは端の歪み（鉤・交点の乱れ）を落とし、接線を合わせた 3 次ベジェで橋を架け、橋の周りだけ均す。
    戻り値: (new, dev, radius) または None
      dev    … 落とした端の点が新しい曲線から外れた最大距離（px）
      radius … 継ぎ目での曲がりの半径の目安（px）。小さいほど「角」で、1 本の滑らかな線ではない
    """
    la, lb = arc_of(Aa[:, :2]), arc_of(Ba[:, :2])
    t = (2.0 + 2.0 * rr) if trim is None else trim
    ta, tb = min(t, la[-1] * 0.3), min(t, lb[-1] * 0.3)
    Ak, Bk = Aa[la <= la[-1] - ta], Ba[lb >= tb]
    if len(Ak) < 3 or len(Bk) < 3:
        return None
    look = max(8.0, 3.0 * rr)

    def tangent(seg_from_joint):  # 継ぎ目側が先頭の点列 → 継ぎ目へ向かう単位ベクトル
        arc = arc_of(seg_from_joint[:, :2])
        i = min(len(seg_from_joint) - 1, max(1, int(np.searchsorted(arc, look))))
        v = seg_from_joint[0, :2] - seg_from_joint[i, :2]
        return v / max(np.linalg.norm(v), 1e-9)

    p0, p3 = Ak[-1, :2], Bk[0, :2]
    t0, t1 = tangent(Ak[::-1]), -tangent(Bk)  # どちらも進行方向
    d = float(np.linalg.norm(p3 - p0))
    if d < 1e-6:
        return None
    h = d / 3.0
    m = max(2, int(round(d)))
    u = np.linspace(0, 1, m + 2)[1:-1, None]
    c1, c2 = p0 + t0 * h, p3 - t1 * h
    bz = (1 - u) ** 3 * p0 + 3 * (1 - u) ** 2 * u * c1 + 3 * (1 - u) * u ** 2 * c2 + u ** 3 * p3
    br = Ak[-1, 2] + (Bk[0, 2] - Ak[-1, 2]) * u[:, 0]
    new = resample(np.vstack([Ak, np.column_stack([bz, br]), Bk]), 1.0)
    arc = arc_of(new[:, :2])
    center = arc_of(Ak[:, :2])[-1] + d / 2.0
    zone = d / 2.0 + max(8.0, 3.0 * rr)
    w = np.clip(1.0 - (np.abs(arc - center) - zone) / 10.0, 0.0, 1.0)
    w = (w * w * (3 - 2 * w))[:, None]
    sm = ndi.gaussian_filter1d(new[:, :2], float(np.clip(1.0 + 0.5 * rr, 1.5, 3.0)), axis=0, mode="nearest")
    new[:, :2] = w * sm + (1 - w) * new[:, :2]
    new[0, :2], new[-1, :2] = Ak[0, :2], Bk[-1, :2]
    dropped = np.vstack([Aa[la > la[-1] - ta][:, :2], Ba[lb < tb][:, :2]])
    dev = float(cKDTree(new[:, :2]).query(dropped)[0].max()) if len(dropped) else 0.0
    turn = math.acos(float(np.clip(t0 @ t1, -1, 1)))
    # 弦に対する横ずれ（平行な別の線をつないだ S 字）も曲がりとして数える
    uu = (p3 - p0) / d
    turn = max(turn, math.acos(float(np.clip(t0 @ uu, -1, 1))) + math.acos(float(np.clip(t1 @ uu, -1, 1))))
    radius = (d + 2.0 * look * 0.5) / max(turn, 1e-3)
    return new, dev, radius


def dense_of(s, catmull_rom_pts):
    """最終ストローク（制御点）→ 1px 間隔の点列 (n, 3)。"""
    P = np.array([[q["x"], q["y"], q["r"]] for q in s["points"]], float)
    C, _ = catmull_rom_pts(P, False, per_seg=12)
    return resample(C, 1.0)


def join_strokes(A, B, ea, eb, catmull_rom_pts, fit_catmull_rom, loose=False, fill_valley=True):
    """最終ストローク A の端 ea と B の端 eb を繋いで 1 本にする。戻り値: (新しいストローク, None) か (None, 理由)。
    継ぎ目の近くだけを作り直し（join_local）、落とした端が外れすぎる／継ぎ目が角になるなら不成立。
    loose=True は VLM が「同じ線」と判断した組向けの、少し緩い許容。"""
    Aa, Ba = dense_of(A, catmull_rom_pts), dense_of(B, catmull_rom_pts)
    if ea == 0:
        Aa = Aa[::-1]
    if eb == 1:
        Ba = Ba[::-1]
    rr = max(float(np.median(Aa[:, 2])), float(np.median(Ba[:, 2])))
    j = join_local(Aa, Ba, rr)
    if j is None:
        return None, "too short to join"
    new, dev, radius = j
    tol_dev = (1.2 if loose else 1.0) + 0.6 * rr
    min_rad = max(2.0 * rr, 5.0) if loose else max(3.0 * rr, 6.0)
    if dev > tol_dev or radius < min_rad:
        return None, "one smooth stroke cannot pass through both (dev %.1fpx, bend radius %.0fpx)" % (dev, radius)
    # 継ぎ目で入り抜きどうしが向き合っていると線幅が谷になる。両側の胴体の太さで埋める
    jn = int(np.argmin(np.linalg.norm(new[:, :2] - (Aa[-1, :2] + Ba[0, :2]) / 2, axis=1)))
    w = int(min(22, jn, len(new) - 1 - jn))
    if fill_valley and w >= 3:
        lo, hi = jn - w, jn + w
        fill = np.linspace(new[lo, 2], new[hi, 2], hi - lo + 1)
        new[lo:hi + 1, 2] = np.maximum(new[lo:hi + 1, 2], fill)
    grade = max(A.get("grade", rr), B.get("grade", rr))
    tol_xy, tol_r = fit_tolerances(grade)
    ctrl = fit_cr_lsq(new, tol_xy, tol_r)
    if ctrl is None:
        ctrl = new[fit_catmull_rom(new, False, tol_xy=tol_xy, tol_r=tol_r)]
    return {
        "closed": False, "tag": "line", "pen": "gpen", "grade": grade,
        "ends": [A["ends"][1 - ea], B["ends"][1 - eb]],
        "len": round(float(arc_of(new[:, :2])[-1]), 1),
        "points": [{"x": round(float(q[0]), 2), "y": round(float(q[1]), 2), "r": round(float(q[2]), 2)} for q in ctrl],
    }, None


def fit_tolerances(grade):
    """制御点の当てはめの許容（位置, 半径）px。位置は太い線でも 1.3px まで（以前は 1.6px で、太い線の形がずれて見えた）。
    半径は太さの 2 割（0.4〜0.7px）。半径を一律 0.4px にすると制御点が 2 割増えるのに、覆えるインクはほとんど変わらなかった。"""
    return min(0.8 + 0.2 * grade, 1.3), float(np.clip(0.2 * grade, 0.4, 0.7))


def end_info(arr, end, r):
    """端点位置と、外向きの接線（交点付近の歪みを避けて少し内側で測る）。"""
    a = arr if end == 0 else arr[::-1]
    arc = arc_of(a[:, :2])
    skip = min(3.0 + 0.5 * r, arc[-1] * 0.25)
    look = skip + max(14.0, 4.0 * r)
    i1 = int(np.searchsorted(arc, skip))
    i2 = min(len(a) - 1, int(np.searchsorted(arc, look)))
    if i2 <= i1:
        i1, i2 = 0, len(a) - 1
    t = a[i1, :2] - a[i2, :2]
    nt = np.linalg.norm(t)
    return a[0, :2].copy(), (t / nt if nt > 1e-6 else np.zeros(2))


def merge_pass(pieces, ink, max_dev_near=40.0, max_dev_far=25.0, hair_gap=3.0, verbose=False):
    """切れている片どうしを、1 本の滑らかな曲線で説明できる場合に統合する。"""
    H, W = ink.shape
    rejected = set()
    for p in pieces:
        p.setdefault("uid", id(p))
    total = 0
    for _ in range(6):
        ends = []
        for pi, p in enumerate(pieces):
            if p is None or p["closed"] or len(p["arr"]) < 4:
                continue
            for e in (0, 1):
                if p["kinds"][e] in MERGEABLE or p["kinds"][e] == "free":
                    pos, t = end_info(p["arr"], e, p["r_nom"])
                    ends.append((pi, e, pos, t))
        if len(ends) < 2:
            break
        tree = cKDTree(np.array([e[2] for e in ends]))
        cands = []
        for a, b in tree.query_pairs(70.0):
            pa_i, ea, pa, ta = ends[a]
            pb_i, eb, pb, tb = ends[b]
            if pa_i == pb_i:
                continue
            A, B = pieces[pa_i], pieces[pb_i]
            if (A["uid"], ea, B["uid"], eb) in rejected:
                continue
            ra, rb = A["r_nom"], B["r_nom"]
            rr = max(ra, rb)
            if max(ra, rb) / max(min(ra, rb), 0.4) > 2.5:
                continue
            d = float(np.linalg.norm(pb - pa))
            dev = math.degrees(math.acos(float(np.clip(-(ta @ tb), -1, 1))))
            if A["kinds"][ea] == "free" or B["kinds"][eb] == "free":
                # 画像側で切れている端（かすれ・インク飛び）: 髪の毛ほどの隙間で、向きも横ずれも無いときだけ。
                # それ以外の「同じ線か」は意味の判断なので VLM に回す（merge_cands.py）
                if A["kinds"][ea] != B["kinds"][eb] and "junction" in (A["kinds"][ea], B["kinds"][eb]):
                    continue
                off = abs(float((pb - pa)[0] * ta[1] - (pb - pa)[1] * ta[0]))
                if d > hair_gap + 2.5 * rr or dev > 10.0 or off > 0.6 + 0.4 * rr or (pb - pa) @ ta < 0:
                    continue
            elif d <= 2.5 + rr:
                if dev > max_dev_near:
                    continue
            elif d <= 6.0 * rr + 10.0:
                # 離れた端どうし（浅い角度の交差で骨格が共有された区間など）: 弦も一直線で、間がインク
                u = (pb - pa) / d
                if dev > max_dev_far or ta @ u < 0.94 or -(tb @ u) < 0.94:
                    continue
                m = max(3, int(d))
                xs = np.clip(np.round(np.linspace(pa[0], pb[0], m)).astype(int), 0, W - 1)
                ys = np.clip(np.round(np.linspace(pa[1], pb[1], m)).astype(int), 0, H - 1)
                if ink[ys, xs].mean() < 0.9:
                    continue
            else:
                continue
            cands.append((dev + 2.0 * d, a, b))
        used, merged = set(), 0
        for _, a, b in sorted(cands):
            pa_i, ea = ends[a][0], ends[a][1]
            pb_i, eb = ends[b][0], ends[b][1]
            if pa_i in used or pb_i in used:
                continue
            A, B = pieces[pa_i], pieces[pb_i]
            rr = max(A["r_nom"], B["r_nom"])
            Aa = A["arr"] if ea == 1 else A["arr"][::-1]
            Ba = B["arr"] if eb == 0 else B["arr"][::-1]
            # 継ぎ目の近くだけを作り直す（離れた部分の形は動かさない）
            j = join_local(Aa, Ba, rr, trim=rr * 0.8 + 1.0)
            if j is None or j[1] > 1.0 + 0.6 * rr or j[2] < max(3.0 * rr, 6.0):  # 1 本では説明できない
                rejected.add((A["uid"], ea, B["uid"], eb)); rejected.add((B["uid"], eb, A["uid"], ea))
                continue
            new = j[0]
            new[:, 2] = ndi.gaussian_filter1d(new[:, 2], 3.0, mode="nearest")
            n = len(new)
            body = new[int(n * 0.15): max(int(n * 0.85), int(n * 0.15) + 1), 2]
            pieces[pa_i] = {
                "arr": new, "closed": False, "uid": id(new),
                "kinds": [A["kinds"][1 - ea], B["kinds"][1 - eb]],
                "nodes": [-1, -1], "r_nom": float(np.percentile(body, 80)), "len": float(arc_of(new[:, :2])[-1]),
            }
            pieces[pb_i] = None
            used.add(pa_i); used.add(pb_i)
            merged += 1
        pieces = [p for p in pieces if p is not None]
        total += merged
        if not merged:
            break
    if verbose:
        print(f"  merge_pass: {total} merges -> {len(pieces)} pieces")
    return pieces


def csp_samples(P, closed, step=0.5, corner_deg=65.0):
    """制御点 (K,3) → 描かれる線の標本 (m,3)。CLIP STUDIO のベクター線と同じ補間にする（vendor/clipvec の解析による）:
    中心線は uniform Catmull-Rom（開いた端は折り返し、折れ角が corner_deg を超える制御点は角）、
    半径は制御点の間で線形。書き出し（export_clip）が角の印を付ける条件と同じ corner_deg を使う。"""
    P = np.asarray(P, float)
    n = len(P)
    if n == 1:
        return P.copy()
    xy = P[:, :2]
    corner = np.zeros(n, bool)
    if n > 2:
        v = np.diff(xy, axis=0)
        ang = np.arctan2(v[:, 1], v[:, 0])
        da = np.abs((ang[1:] - ang[:-1] + np.pi) % (2 * np.pi) - np.pi)
        corner[1:-1] = np.degrees(da) > corner_deg
    out = []
    for i in range(n if closed else n - 1):
        j = (i + 1) % n
        a, b = xy[i], xy[j]
        p0 = xy[i - 1] if (i > 0 or closed) else 2 * a - b
        p3 = xy[(j + 1) % n] if (j + 1 < n or closed) else 2 * b - a
        if corner[i]:
            p0 = 2 * a - b
        if corner[j]:
            p3 = 2 * b - a
        m = max(2, int(math.ceil(1.3 * float(np.hypot(*(b - a))) / step)))
        t = (np.arange(m) / m)[:, None]
        t2, t3 = t * t, t * t * t
        q = 0.5 * (2 * a + (-p0 + b) * t + (2 * p0 - 5 * a + 4 * b - p3) * t2 + (-p0 + 3 * a - 3 * b + p3) * t3)
        out.append(np.column_stack([q, P[i, 2] + (P[j, 2] - P[i, 2]) * t[:, 0]]))
    out.append(P[0:1] if closed else P[-1:])
    return np.vstack(out)


def raster(strokes, shape, ss=3, fill=True):
    """ストローク群を描いたときの被覆率（0〜1, float32）。線は csp_samples の標本に円を置いて描く。
    fill=True なら、塗りを持つ閉ストローク（ベタの内側）を先に塗る。塗りの輪郭は描かない。
    塗りは囲む面積の大きい順に重ねる（黒ベタ → その中の白抜き → 白抜きの中にある別の黒ベタ → …）。
    「黒を全部塗ってから白抜きを全部抜く」順にすると、白抜きの中にある黒ベタ（白い胸当ての上の黒いリボン）が消える。"""
    H, W = shape
    img = np.zeros((H * ss, W * ss), np.uint8)
    f = 16

    def sub(v):  # 画素中心の座標 → ss 倍の格子の座標（固定小数）
        return np.round(((np.asarray(v, float) + 0.5) * ss - 0.5) * f).astype(np.int64)

    todo = []
    for s in strokes:
        if len(s["points"]) < 1:
            continue
        P = np.array([[p["x"], p["y"], p["r"]] for p in s["points"]], float)
        C = csp_samples(P, bool(s.get("closed")), step=0.5)
        g = s.get("fill", {}).get("gray") if s.get("closed") else None
        todo.append((g, C))
    if fill:
        polys = [(g, sub(C[:, :2]).astype(np.int32)) for g, C in todo if g is not None]
        for g, q in sorted(polys, key=lambda t: -abs(cv2.contourArea((t[1] / f).astype(np.float32)))):
            cv2.fillPoly(img, [q], 1 if g >= 50 else 0, cv2.LINE_8, 4)
    for g, C in todo:
        if g is not None:
            continue
        c = sub(C[:, :2])
        rr = np.maximum(np.round(np.maximum(C[:, 2], 0.2) * ss * f), 1).astype(np.int64)
        for (x, y), r in zip(c, rr):
            cv2.circle(img, (int(x), int(y)), int(r), 1, -1, cv2.LINE_8, 4)
    return img.reshape(H, ss, W, ss).mean(axis=(1, 3), dtype=np.float32)


def prune_redundant(strokes, beta, max_len=45.0, min_new=0.35, verbose=False):
    """長い線から順に置き、既に描かれたインクしか担わない短片を捨てる。戻り値: (残すストローク, 被覆マスク)"""
    canvas = ndi.binary_dilation(beta, iterations=1)
    order = sorted(range(len(strokes)), key=lambda i: -strokes[i]["len"])
    keep = [True] * len(strokes)
    for i in order:
        s = strokes[i]
        C = csp_samples(np.array([[p["x"], p["y"], p["r"]] for p in s["points"]], float), s["closed"])
        x0 = int(max(0, C[:, 0].min() - C[:, 2].max() - 2)); y0 = int(max(0, C[:, 1].min() - C[:, 2].max() - 2))
        x1 = int(min(canvas.shape[1], C[:, 0].max() + C[:, 2].max() + 3)); y1 = int(min(canvas.shape[0], C[:, 1].max() + C[:, 2].max() + 3))
        if x1 <= x0 or y1 <= y0:
            continue
        local = [{"x": x - x0, "y": y - y0, "r": r} for x, y, r in C]
        m = raster([{"points": local, "closed": False}], (y1 - y0, x1 - x0), fill=False) >= 0.5
        sub = canvas[y0:y1, x0:x1]
        tot = int(m.sum())
        if s["len"] < max_len and tot and (m & ~sub).sum() / tot < min_new:
            keep[i] = False
            continue
        sub |= m
    out = [s for s, k in zip(strokes, keep) if k]
    if verbose:
        print(f"  prune_redundant: {len(strokes)} -> {len(out)}")
    return out, canvas


def dot_strokes(canvas, ink, cov, max_area=40, verbose=False):
    """ストロークが 1 画素も掛かっていない小さなインクの島（点）を、長さ 1px の 2 点ストロークにする。

    骨格が 1 画素にしかならない島（2×2 画素の点など）は、線としては拾われない。意図して打たれた点（そばかす、
    目の下の点）なので落とさない。位置は被覆率の重心、太さは被覆率の合計（面積）が合うように決める。"""
    lab, n = ndi.label(ink, structure=np.ones((3, 3)))
    if not n:
        return []
    idx = np.arange(1, n + 1)
    area = ndi.sum_labels(ink, lab, idx)
    hit = ndi.sum_labels(canvas & ink, lab, idx)
    out = []
    H, W = ink.shape
    for i, sl in zip(idx, ndi.find_objects(lab)):
        if hit[i - 1] > 0 or area[i - 1] > max_area:
            continue
        y0, y1 = max(0, sl[0].start - 1), min(H, sl[0].stop + 1)
        x0, x1 = max(0, sl[1].start - 1), min(W, sl[1].stop + 1)
        comp = lab[y0:y1, x0:x1] == i
        near = ndi.binary_dilation(comp, structure=np.ones((3, 3))) & ((lab[y0:y1, x0:x1] == 0) | comp)
        w = np.where(near, cov[y0:y1, x0:x1], 0.0)
        A = float(w.sum())
        if A < 1.5:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        cx, cy = float((w * xx).sum() / A), float((w * yy).sum() / A)
        axis = np.array([1.0, 0.0])
        py, px = np.nonzero(comp)
        if len(px) >= 3:
            q = np.column_stack([px, py]).astype(float)
            _, sv, vt = np.linalg.svd(q - q.mean(0), full_matrices=False)
            if sv[0] > 1.3 * max(sv[1], 1e-6):
                axis = vt[0]
        r = (-1.0 + math.sqrt(1.0 + math.pi * A)) / math.pi   # 長さ 1 の線の面積 πr² + 2r = A
        r = float(np.clip(r, 0.4, 4.0))
        out.append({"closed": False, "tag": "line", "pen": "gpen", "grade": round(r, 2), "ends": ["stop", "stop"], "len": 1.0,
                    "points": [{"x": round(cx - 0.5 * axis[0], 2), "y": round(cy - 0.5 * axis[1], 2), "r": round(r, 2)},
                               {"x": round(cx + 0.5 * axis[0], 2), "y": round(cy + 0.5 * axis[1], 2), "r": round(r, 2)}]})
    if verbose:
        print(f"  dot_strokes: {len(out)} dots")
    return out


def overdraw_details(canvas, ink, min_area=6, max_r=6.0, verbose=False):
    """線とベタを置いたあとに残るインクの塊を、重ね書きの短いストロークで補う（方針 1:
    中心線 1 本で表せない形は、ベタや他のストロークを足して補う）。

    canvas は「いまのストロークを CLIP STUDIO と同じ描き方で描いたときに塗られる画素」。残るのは、線の合流部や
    衝突部のインク溜まり、線端のふくらみ、線とベタの付け根の隅。縁に沿った幅 1〜2px の筋は対象にしない。
    塊ごとに「インクに内接する円」を、塊をいちばん多く覆う順に選ぶ。円はインクの内側なので、既に描いた線に
    重なってよく、はみ出さない。隣り合う円は 1 本の短い線に繋ぎ、単独の円は点（長さ 1px の線）にする。"""
    H, W = ink.shape
    # 対象は、縦にも横にも 3px の厚みがある芯を持つ塊（芯の周り 1px まで）。細い線の縁の欠けや 2px の筋まで
    # 拾うと、1 枚に数百本の点が入る（b25 で 448 本。この条件で 189 本）
    left = ink & ~canvas
    res = ndi.binary_dilation(ndi.binary_opening(left, structure=ndi.generate_binary_structure(2, 1))) & left
    lab, n = ndi.label(res, structure=np.ones((3, 3)))
    if not n:
        return []
    cap = np.minimum(ndi.distance_transform_edt(ink) - 0.4, max_r)
    area = ndi.sum_labels(res, lab, np.arange(1, n + 1))
    pad = int(math.ceil(max_r)) + 1
    out = []
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        if area[i - 1] < min_area:
            continue
        y0, y1 = max(0, sl[0].start - pad), min(H, sl[0].stop + pad)
        x0, x1 = max(0, sl[1].start - pad), min(W, sl[1].stop + pad)
        by, bx = np.nonzero(lab[y0:y1, x0:x1] == i)
        B = np.column_stack([bx, by]).astype(float)
        cy, cx = np.nonzero(cap[y0:y1, x0:x1] >= 0.7)
        if not len(cy):
            continue
        Cc = np.column_stack([cx, cy]).astype(float)
        cr = cap[y0:y1, x0:x1][cy, cx]
        D = np.linalg.norm(Cc[:, None, :] - B[None, :, :], axis=2)
        inside = D <= cr[:, None]
        left = np.ones(len(B), bool)
        discs = []
        while left.sum() >= 3 and len(discs) < 8:
            gain = (inside & left[None]).sum(1)
            k = int(np.argmax(gain - 0.01 * cr))  # 同じだけ覆えるなら小さい円
            if gain[k] < max(3, 0.12 * len(B)):
                break
            got = inside[k] & left
            r = float(min(cr[k], D[k][got].max() + 0.5))
            discs.append((Cc[k, 0] + x0, Cc[k, 1] + y0, max(r, 0.7)))
            left &= ~inside[k]
        if not discs:
            continue
        d = np.array(discs)
        axis = np.array([1.0, 0.0])
        if len(B) >= 3:
            _, _, vt = np.linalg.svd(B - B.mean(0), full_matrices=False)
            axis = vt[0]
        d = d[np.argsort(d[:, :2] @ axis)]
        chains = [[d[0]]]
        for q in d[1:]:
            p = chains[-1][-1]
            gap = float(np.hypot(q[0] - p[0], q[1] - p[1]))
            if gap < 1.0:
                if q[2] > p[2]:
                    chains[-1][-1] = q
            elif gap <= p[2] + q[2] + 1.0:
                chains[-1].append(q)
            else:
                chains.append([q])
        for ch in chains:
            a = np.array(ch)
            if len(a) == 1:
                a = np.array([[a[0, 0] - 0.5 * axis[0], a[0, 1] - 0.5 * axis[1], a[0, 2]],
                              [a[0, 0] + 0.5 * axis[0], a[0, 1] + 0.5 * axis[1], a[0, 2]]])
            L = float(arc_of(a[:, :2])[-1])
            out.append({"closed": False, "tag": "detail", "pen": "gpen", "grade": round(float(np.median(a[:, 2])), 2),
                        "ends": ["stop", "stop"], "len": round(L, 1),
                        "points": [{"x": round(float(q[0]), 2), "y": round(float(q[1]), 2), "r": round(float(q[2]), 2)} for q in a]})
    if verbose:
        print(f"  overdraw_details: {len(out)} detail strokes")
    return out


# ----------------------------------------------------------------------------
# 制御点そのものを最適化する当てはめ
# ----------------------------------------------------------------------------
def _cr_basis(u, K):
    """uniform Catmull-Rom（端点重複）の基底行列。u は [0, K-1] のパラメータ、戻り値 (len(u), K)。"""
    seg = np.minimum(np.floor(u).astype(int), K - 2)
    t = u - seg
    t2, t3 = t * t, t * t * t
    b = np.stack([0.5 * (-t + 2 * t2 - t3), 0.5 * (2 - 5 * t2 + 3 * t3),
                  0.5 * (t + 4 * t2 - 3 * t3), 0.5 * (-t2 + t3)], 1)
    A = np.zeros((len(u), K))
    rows = np.arange(len(u))
    for k in range(4):
        np.add.at(A, (rows, np.clip(seg - 1 + k, 0, K - 1)), b[:, k])
    return A


FIT_BIAS = 0.6  # 当てはめた曲線が点列の片側へ寄り続けてよい大きさ（px。弧長 σ=4px でならした符号付きのずれ）
FIT_R_SLACK = 1.5  # 線幅が急に変わる所で、線幅の変化の位置が線に沿ってずれてよい長さ（px）


def soften_r(arr, closed=False):
    """半径の段差を、描かれる形を変えずに坂にする。

    半径 R の円は、線に沿って d だけ離れた所の半径 R−d の円を含む。だから r(s) を max_t (r(t) − |s−t|) まで
    上げても、塗られる画素は変わらない。交点のインク溜まりで半径を内接円まで上げた所は 1px で 2px 以上変わる
    段差になっていて、そのままだと当てはめが段差を追って線全体の制御点が 1〜2px 間隔になる（b02 の右目の上辺）。"""
    a = arr.copy()
    seg = np.linalg.norm(np.diff(a[:, :2], axis=0), axis=1)
    r = a[:, 2]
    for _ in range(2 if closed else 1):
        for i in range(1, len(r)):
            r[i] = max(r[i], r[i - 1] - seg[i - 1])
        if closed:
            r[0] = max(r[0], r[-1] - 1.0)
        for i in range(len(r) - 2, -1, -1):
            r[i] = max(r[i], r[i + 1] - seg[i])
        if closed:
            r[-1] = max(r[-1], r[0] - 1.0)
    return a


def fit_cr_lsq(dense, tol_xy, tol_r, fair=0.06, bend=1.0, max_pts=60):
    """開いたストロークを、できるだけ少ない制御点の uniform Catmull-Rom で当てはめる。

    従来は「点列の上から制御点を選ぶ」だけだった。ここでは制御点の位置と半径を最小二乗で解く:
      * 制御点の数 K を小さい方から試し、誤差が許容内に入った最小の K を採る
      * 制御点はほぼ等間隔に置く（uniform Catmull-Rom は等間隔のとき最もうねらない）。
        曲がりのきつい所だけ少し密にする
      * 制御点列の 2 階差分にペナルティを掛け、うねりを抑える（fairness）
    戻り値: (K,3) の制御点。当てはまらなければ None（呼び出し側が従来法へ）。
    """
    n = len(dense)
    if n < 3:
        return None
    xy = dense[:, :2]
    seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    L = arc[-1]
    if L < 2.0:
        return None
    # 曲率で重み付けしたパラメータ（きついカーブで密に）
    h = min(4, (n - 1) // 2)
    kap = np.zeros(n)
    if h >= 1 and n > 2 * h:
        d1 = xy[2 * h:] - xy[h:-h]
        d0 = xy[h:-h] - xy[:-2 * h]
        cross = d0[:, 0] * d1[:, 1] - d0[:, 1] * d1[:, 0]
        dot = (d0 * d1).sum(1)
        ang = np.abs(np.arctan2(cross, dot))
        ds = np.maximum(arc[2 * h:] - arc[:-2 * h], 1e-6) / 2.0
        kap[h:-h] = ang / ds
        kap = ndi.gaussian_filter1d(kap, 3.0, mode="nearest")
    # 線幅が急に変わる区間（入り抜き）も密にする。等間隔のままだと全体の点数が膨らむ
    drds = np.abs(np.gradient(ndi.gaussian_filter1d(dense[:, 2], 1.5, mode="nearest"), np.maximum(arc, 1e-9) if False else 1.0))
    wgt = 1.0 + bend * np.minimum(kap * 18.0, 3.0) + np.minimum(drds * 14.0, 3.0)
    tau = np.concatenate([[0.0], np.cumsum(0.5 * (wgt[1:] + wgt[:-1]) * seg)])
    tau /= tau[-1]
    tree = cKDTree(xy)
    # 線幅が急に変わる所では、変化の位置が線に沿って少しずれても見た目は変わらない。その分だけ半径の許容を緩める。
    # 緩めないと、数 px の山（インク溜まり）を追うために線全体の制御点が増える。追いきれなかった山は重ね書きが補う
    slope = np.abs(np.gradient(dense[:, 2])) / np.maximum(np.gradient(arc), 1e-6)
    tol_r_at = tol_r + FIT_R_SLACK * ndi.maximum_filter1d(slope, 5, mode="nearest")
    K = 2
    while K <= max_pts:
        if K == 2:
            P = dense[[0, -1]].copy()
            t = (arc / L)[:, None]
            fit = P[0] + (P[1] - P[0]) * t
            curve = fit
        else:
            u = tau * (K - 1)
            A = _cr_basis(u, K)
            # うねりを抑えるペナルティは 3 階差分（曲がりの変化）に掛ける。2 階差分（曲がりそのもの）に掛けると
            # 曲線が弦の側へ寄り、太い線が曲がりの内側へずれる
            D3 = np.zeros((max(K - 3, 0), K))
            for i in range(K - 3):
                D3[i, i:i + 4] = (-1.0, 3.0, -3.0, 1.0)
            lam = math.sqrt(fair * n / K)
            pin = np.zeros((2, K)); pin[0, 0] = pin[1, K - 1] = 1e3
            M = np.vstack([A, lam * D3, pin])
            rhs = np.vstack([dense, np.zeros((len(D3), 3)), 1e3 * dense[[0, -1]]])
            P, *_ = np.linalg.lstsq(M, rhs, rcond=None)
            P[0], P[-1] = dense[0], dense[-1]
            uu = np.linspace(0, K - 1, max(8 * K, int(L / 1.5)))
            curve = _cr_basis(uu, K) @ P
        d1, j = cKDTree(curve[:, :2]).query(xy)          # 点列 → 曲線（取りこぼし）
        d2, _ = tree.query(curve[:, :2])                 # 曲線 → 点列（はみ出し・ループ）
        r_err = np.abs(curve[j, 2] - dense[:, 2])
        ok = d1.max() <= tol_xy and d2.max() <= tol_xy * 1.3 and (r_err <= tol_r_at).all()
        if ok and FIT_BIAS and n >= 8:
            # 片側へ寄り続けるずれ（弦で弧を切る、曲線の内側を回る）は、線の片側が欠けて見える
            jj = np.clip(j, 1, len(curve) - 2)
            tg = curve[jj + 1, :2] - curve[jj - 1, :2]
            dv = xy - curve[j, :2]
            sd = (tg[:, 0] * dv[:, 1] - tg[:, 1] * dv[:, 0]) / np.maximum(np.hypot(tg[:, 0], tg[:, 1]), 1e-9)
            ok = np.abs(ndi.gaussian_filter1d(sd, 4.0, mode="nearest")).max() <= FIT_BIAS
        if ok:
            P[:, 2] = np.maximum(P[:, 2], 0.25)
            return P
        K = K + 1 if K < 12 else int(math.ceil(K * 1.15))
    return None
