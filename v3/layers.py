#!/usr/bin/env python3
"""v3 Stage A: 決定的レイヤ分離 ― 入力画像を「線インク／ベタ／トーン／白」に分ける。

従来は VLM が毎ジョブ threshold を試行錯誤し（180/140/100/70/55...）、ベタ白抜きや
網点除去のスクリプトをその場で書いていた。ここではそれを 1 本の決定的な処理に固定する。

考え方:
  * 背景レベル B = 「線を取り除いた塗り面」の明るさ。平滑化した画像にグレースケールの
    closing（細い暗部の除去）を掛けて得る。白地では B≈255、トーン上では B≈トーンの平均。
  * 線インク = B に対して十分暗く、かつ絶対的にも暗い画素。トーンの網点は平滑化で
    B 付近に均されるので、同じ式で落ちる（threshold の手動調整が不要になる）。
  * ベタ = インクのうち、局所幅が depth 以上の塊（EDT の芯から測地膨張で復元）。
  * トーン = インクでなく、B が中間グレーの領域。
"""
from __future__ import annotations

import numpy as np
import cv2
from scipy import ndimage as ndi
from skimage.feature import hessian_matrix, hessian_matrix_eigvals
from skimage.morphology import skeletonize


def ridge_strength(g, sigma=1.0):
    """暗い尾根の強さ: ヘッセ行列（σ=sigma px）の固有値を、大きい順に 2 つ。σ² を掛けて、σ が違っても同じ物差しで比べられるようにする
    （幅が σ ほどの線は、濃さが同じなら同じ強さになる）"""
    ev = hessian_matrix_eigvals(hessian_matrix(g, sigma=sigma, order="rc", use_gaussian_derivatives=False))
    return ev[0] * (sigma * sigma), ev[1] * (sigma * sigma)


def faint_lines(g, ink, B, hi=12.0, lo=6.0, mean_min=14.0, min_len=4, aniso=0.6, bend_max=0.12, bend_free=1, ground="white",
                bridge=True, ridge=None, split=None):
    """白地の上の薄い細線（頬のハッチング、目の上の線、畳の目）の芯を、1 画素幅のマスクで返す。

    幅 1px ほどで濃さが半分程度の線は、均した濃さがインクのしきい値（背景の 62%）に届かず、丸ごと落ちる。
    暗い尾根の強さ（ヘッセ行列の最大固有値、σ=1px）で拾う: lo 以上の画素を、hi 以上の画素を含む塊だけたどる。
    線と粒の区別は 3 つ: 尾根が線状であること（もう一方の固有値が小さい。点は両方大きい）、塊の芯に沿った
    尾根の強さの平均が mean_min 以上であること（薄いトーンの粒が繋がった筋は 7〜11、描かれた線は 15 以上）、
    芯がジグザグでないこと（折れと枝分かれの画素が、長さの bend_max 倍か bend_free 個の多いほう以下）。
    対象は白地だけ。白地かどうかは 3 通りに測り、どれかが成り立てばよい: 細い暗部を closing で消した B が 215 以上、
    近くのインクでない画素の平均が 215 以上、近く（σ=3px）の画素の半分以上が白い（210 以上）。
    B は太いインクのそばで暗くなり、平均は細い線が密に並ぶ所（帯の模様、ハッチング）で線そのものの暗さで下がる。
    線が放射状に集まる所（花の模様の中心）では両方とも下がるが、線のあいだの画素は白いままである。
    トーンの上ではどれも成り立たない（網点のあいだの画素は白くない）。

    既に取れたインクに接する塊は、インクの縁を取り巻く輪（縁の内側のぼけ）と区別するため、インクから 2px より先へ
    3 画素以上伸びているものだけを残す。ただし、飛び飛びに取れた 1 本の線の隙間（6px 以下）を埋める塊は残す
    （捨てると線が切れたままになる）。隙間とみなすのは、塊が近くで別々になっている細いインク（幅 2px ほどまで）を
    2 つ繋ぎ、塊に折れや枝分かれが無く、塊とその両側のインク（塊から 4px まで）が 1 本のまっすぐな細い帯に収まるとき。
    網点どうしのあいだや、別々の線の角と角のあいだは繋がない。bridge=False でこの例外を止める
    （粒を落とす前に使うと、斜めに並んだトーンの粒が繋がって、粒として落ちなくなる）。

    ground は、どの地の上を対象にするか。"white" が上の白地。残りの 2 つは、上の白地の判定に掛からない所の細線を拾う
    （ハッチングのように細い線が 5px ほどの間隔で並ぶ所や、トーンと線に挟まれた狭い白地では、線そのものが「地」を
    暗くして、上の 3 通りの判定がどれも成り立たない）。どちらも、候補は尾根の峰だけに絞る
    （2〜3px 離れて並ぶ線の候補が横に繋がると、芯が線と線のあいだを通る）。

    ground="near_white": 黒に近い細線だけを拾う（separate_layers の profile="clean"）。白地の判定を
    「3px 以内に紙の白（215 以上）の画素がある」まで緩める。これは粗い網点や砂目のトーンの上でも成り立つので、
    代わりに形を厳しく見る: 芯の濃さ（縦横 3px の最小値）の平均が紙の白の 45% 未満、芯のどこも薄くない
    （濃さの 90% 点が紙の白の 60% 未満）、長さ min_len 以上（既に取れたインクから続く塊は、その半分以上）、
    まっすぐ（縦横の広がりが長さの 9 割以上。40px 以上の塊は問わない）、線の片側が線に沿ってずっと白い。
    トーンの粒の筋はほぼ出ないが、トーンの上の線と影の中の線、淡い線は拾えない。

    ground="any": 地を問わずに拾う（separate_layers の profile="recall"。トーンの上の線、影の中の畳の目、ハッチング、
    トーンと線に挟まれた狭い白地の線）。前段では検出漏れのほうが問題なので、白地の判定をやめて、形だけで決める。
    芯は枝分かれの画素で切り、切れた 1 本ずつを見る（交差する線の網を 1 つの塊として見ると、枝分かれの多さで丸ごと落ちる）。
    残した線に接する枝分かれの画素は戻し、別々の芯の端が 1 画素あきで向かい合う所は埋める。
    長さ min_len 以上（既に取れたインクから続くものは、その半分以上）、まっすぐに近い（縦横の広がりが長さの 75% 以上。
    40px 以上は問わない）、折れが少ない、尾根の強さの平均が mean_min 以上。
    網点や砂目、織り目のトーンでも、粒が並んだ筋がこの条件を通る。それは短い線として出る（分離しない）。

    split=True なら、芯を枝分かれの画素で切って 1 本ずつ見る（ground="any" ではいつもそうする）。線が格子や網になっている所
    （屋根の垂木、柵）を白地で拾うときに使う。切らないと、網の全体が 1 つの塊として、枝分かれの多さで丸ごと落ちる。"""
    split = (ground == "any") if split is None else split
    l1, l2 = ridge if ridge is not None else ridge_strength(g)
    free = (~ndi.binary_dilation(ink, iterations=2)).astype(np.float32)
    wsum = cv2.GaussianBlur(free, (0, 0), 5.0)
    Bf = np.where(wsum > 0.03, cv2.GaussianBlur(g * free, (0, 0), 5.0) / np.maximum(wsum, 1e-6), B)
    weak = (l1 >= lo) & (l2 < aniso * l1) & ~ink
    if ground == "white":
        weak &= (np.maximum(B, Bf) >= 215) | (cv2.GaussianBlur((g >= 210).astype(np.float32), (0, 0), 3.0) >= 0.5)
    else:
        # 尾根の峰だけに絞る。2〜3px 離れて並ぶ線（二重線、花の模様の中心に集まる線）の候補が横に繋がると、
        # 細線化した芯が線と線のあいだを通ってしまう
        weak &= l1 >= 0.75 * cv2.dilate(l1, np.ones((3, 3), np.uint8))
        if ground == "near_white":
            weak &= cv2.dilate(g, np.ones((7, 7), np.uint8)) >= 215
    st = np.ones((3, 3), bool)
    lab, _ = ndi.label(weak | ink, structure=st)
    cand = weak & np.isin(lab, np.unique(lab[weak & (l1 >= hi)]))
    # 短い線や点は芯が「線状」の条件を外れて、候補が輪になる。小さな穴は埋めてから細線化する（輪のまま線にしない）
    hole = ndi.binary_fill_holes(cand) & ~cand & ~ink
    hlab, hn = ndi.label(hole)
    if hn:
        cand |= np.isin(hlab, np.arange(1, hn + 1)[ndi.sum_labels(hole, hlab, np.arange(1, hn + 1)) <= 6])
    # インクと一緒に細線化して、インクから続く線は繋がったまま取り出す
    sk = skeletonize(cand | ink) & ~ink
    junc = np.zeros_like(sk)
    if split:
        # 枝分かれの画素で切って、1 本ずつ見る。残した線に接する枝分かれの画素は、最後に戻す
        u = sk.astype(np.float32)
        junc = sk & (cv2.filter2D(u, -1, np.ones((3, 3), np.float32), borderType=cv2.BORDER_CONSTANT) - u >= 3)
        sk &= ~junc
    lab, n = ndi.label(sk, structure=st)
    if not n:
        return sk
    idx = np.arange(1, n + 1)
    length = ndi.sum_labels(sk, lab, idx)
    touch = ndi.sum_labels(sk & ndi.binary_dilation(ink, structure=st), lab, idx) > 0
    # インクの点や線の縁を取り巻く輪は、インクから 2px 以内に収まる。そこから先へ伸びているものだけを残す
    n_far = ndi.sum_labels(sk & ~ndi.binary_dilation(ink, structure=st, iterations=2), lab, idx)
    # 細いトーンの帯（太い線に沿った幅 5px ほどの網点）は、まわりの白地のせいで白地とみなされ、粒が繋がってジグザグの筋になる。
    # 描かれた線の芯は画素単位で折れない。芯の画素のうち、直角以上に折れる画素と枝分かれの画素を数え、多いものを捨てる
    # （実測: 描かれた線はほぼ 5% 未満、粒の筋は 15% 以上）
    u = sk.astype(np.float32)
    kx = np.array([[-1.0, 0.0, 1.0]] * 3, np.float32)
    nb = cv2.filter2D(u, -1, np.ones((3, 3), np.float32), borderType=cv2.BORDER_CONSTANT) - u
    sx = cv2.filter2D(u, -1, kx, borderType=cv2.BORDER_CONSTANT)
    sy = cv2.filter2D(u, -1, kx.T.copy(), borderType=cv2.BORDER_CONSTANT)
    bend = sk & (((nb == 2) & (sx * sx + sy * sy >= 2)) | (nb >= 3))
    n_bend = ndi.sum_labels(bend, lab, idx)
    ok = (ndi.mean(l1, lab, idx) >= mean_min) & (n_bend <= np.maximum(bend_free, bend_max * length))
    # 飛び飛びに取れた 1 本の線の隙間を埋める塊
    joins = np.zeros(n, bool)
    sl = ndi.find_objects(lab)
    H, W = g.shape
    width = ndi.distance_transform_edt(ink)
    for k in np.nonzero(ok & touch & (n_far < 3) & (n_bend == 0))[0] if bridge else ():
        y0, y1 = max(0, sl[k][0].start - 5), min(H, sl[k][0].stop + 5)
        x0, x1 = max(0, sl[k][1].start - 5), min(W, sl[k][1].stop + 5)
        sub = ink[y0:y1, x0:x1]
        il, m = ndi.label(sub, structure=st)
        if m < 2:
            continue
        own = lab[y0:y1, x0:x1] == k + 1
        ids = np.unique(il[ndi.binary_dilation(own, structure=st) & sub])
        if len(ids) != 2:
            continue
        side = np.isin(il, ids) & ndi.binary_dilation(own, structure=st, iterations=4)
        if width[y0:y1, x0:x1][side].max() > 1.5 or min(int((side & (il == i)).sum()) for i in ids) < 2:
            continue
        py, px = np.nonzero(side | own)
        ev = np.linalg.eigvalsh(np.cov(np.vstack([py, px])))
        joins[k] = ev[0] <= 0.9 ** 2 and ev[1] >= 9.0 * ev[0]
    if ground == "white":
        ok &= np.where(touch, (n_far >= 3) | joins, length >= min_len)
    else:
        extent = np.array([max(q[0].stop - q[0].start, q[1].stop - q[1].start) for q in sl])
        ok &= (extent >= (0.75 if ground == "any" else 0.9) * length) | (length >= 40)
        ok &= joins | np.where(touch, (n_far >= 3) & (length >= min_len // 2), length >= min_len)
    if ground == "near_white":
        paper = float(np.median(g[g >= 215])) if int((g >= 215).sum()) >= 100 else 255.0
        gmin = cv2.erode(g, np.ones((3, 3), np.uint8))
        ok &= ndi.mean(gmin, lab, idx) < 0.45 * paper
        g_s = cv2.GaussianBlur(g, (0, 0), 0.8)
        for k in np.nonzero(ok & ~joins)[0]:
            own = lab[sl[k]] == k + 1
            if np.percentile(gmin[sl[k]][own], 90) >= 0.6 * paper:
                ok[k] = False
                continue
            # 線の片側が、線に沿ってずっと白いこと。網点や織り目のトーンでは、斜めに並んだ粒がまっすぐな暗い筋になるが、
            # 筋の両脇には隣の粒が周期的に現れる。塊の向き（主軸）に直交する方向へ 2px と 3px ずらした位置の濃さを
            # 塊に沿って平均し、いちばん明るいものが紙の白の 85% 以上であること
            # （実測: 網点の筋は 0.72〜0.81、ハッチングやトーンの隣の線は 0.88〜0.97）
            py, px = np.nonzero(own)
            py = py + sl[k][0].start
            px = px + sl[k][1].start
            ny, nx = np.linalg.eigh(np.cov(np.vstack([py, px])))[1][:, 0]
            ok[k] = max(float(ndi.map_coordinates(g_s, [py + q * ny, px + q * nx], order=1, mode="nearest").mean())
                        for q in (2.0, 3.0, -2.0, -3.0)) >= 0.85 * paper
    out = sk & np.isin(lab, idx[ok])
    # 枝分かれの画素は 2〜3 個かたまっている。残した線に接するかたまりを、丸ごと戻す（1 個でも欠けると線が切れる）
    out |= ndi.binary_propagation(junc & ndi.binary_dilation(out, structure=st), structure=st, mask=junc)
    if split:
        # 曲がり角では尾根が線状の条件を外れ、芯が 1 画素だけ途切れる。別々の芯の端どうしが 1 画素あきで向かい合う所を埋める
        u = out.astype(np.float32)
        tip = out & (cv2.filter2D(u, -1, np.ones((3, 3), np.float32), borderType=cv2.BORDER_CONSTANT) - u == 1)
        olab, _ = ndi.label(out, structure=st)
        t = np.where(tip, olab, 0).astype(np.float32)
        hi_id = cv2.dilate(t, np.ones((3, 3), np.uint8))
        lo_id = -cv2.dilate(np.where(tip, -t, -1e9).astype(np.float32), np.ones((3, 3), np.uint8))
        out |= (hi_id > 0) & (lo_id < hi_id) & ~ink
    return out


# 白地の判定に掛からない所の細線の拾い方（separate_layers の profile）。faint_lines に渡す引数
PROFILES = {
    "recall": dict(ground="any", mean_min=11.0, min_len=6),
    "clean": dict(ground="near_white", mean_min=14.0, min_len=12),
}


BETA_CUT_MIN = 50.0  # ベタの中で白抜きとみなす画素の、明るさの下限（濃い灰色の面を白抜きにしない）
R_FAT = 11.0  # これより太い所（この半径の円が入る所）は、線にせずベタのままにする（px）
SOLID_RAMP = 3  # ベタの際で、地の推定から外す幅（px）。縁の中間調の幅
T_FULL = 90.0  # 地がこれ以上明るければ、紙の白までそろえる
T_NONE = 60.0  # 地がこれ以下なら、そろえない（濃いトーンやベタに近い黒い面。持ち上げると、黒い面がインクでなくなる。b11 の髪）


def flatten_gain(T, tex, paper):
    """地を紙の白にそろえるために、入力の濃さに掛ける倍率。粒のある地（tex=1）と暗い地（T_NONE 以下）は 1、
    そのあいだ（T_NONE〜T_FULL）は倍率を連続に下げる（倍率は最大でも paper/T_FULL。地のむらを 3 倍近くまでしか増やさない）"""
    full = paper / np.clip(T + (paper - T) * tex, T_FULL, paper)
    return 1.0 + (full - 1.0) * np.clip((T - T_NONE) / (T_FULL - T_NONE), 0.0, 1.0)


def ground_level(gray, line_max_width=14.0, ink_black=36.0, depth=8.0):
    """線とベタを除いた「地」の明るさ。戻り値: (T, 粒のある地の重み 0〜1, 紙の白)

    入力は、トーンを想定した滑らかな灰色の面に線が引かれていることが多い。灰色の地の上の線は、白地の線と同じ濃さでも
    「地に対する暗さ」が足りずに落ちる。先に地を求めておき、separate_layers は地を割って白地にそろえた画像から線を拾う。

      * 細い暗部（線、点、網点の粒）を closing で消す。3×3 の中央値を先に掛けて、地のざらつきが closing で
        明るいほうへ寄るのを抑える（中央値も closing も、まっすぐな濃淡の境界は動かさない）。
      * closing で消えた所（線とその縁の中間調）と、closing でも黒いままの所（ベタ）は、外側のいちばん近い地の値で埋める。
        線の両側で地が違うとき（白い顔と灰色の背景のあいだの輪郭線）、地の境目が線の芯の下に来る。
      * 粒のある地（網点、砂目、織り目）は対象にしない。粒は closing で消えて、粒のあいだの明るさが地になる。そこを
        白地にそろえると、粒が白地の点や短い線として残る。粒のある地は、暗い細部と地が縦にも横にも細かく入れ替わる
        （縦横 25px の窓で、横の並びでも縦の並びでも 1px あたり 0.16 回以上。周期 12px 以下の網点や網目に当たる）。
        線は、横切る向きにしか入れ替わらない。粒のある地では重み 1 を返す（そこでは地を紙の白とみなして、これまでどおりに扱う）。
        斜めに密に並ぶハッチング（間隔 9px 以下）も粒のある地とみなされるが、そこはこれまでどおりに扱われるだけで、害は無い。"""
    g8 = np.ascontiguousarray(gray, dtype=np.uint8)
    m = cv2.medianBlur(g8, 3)
    k = int(line_max_width) | 1
    C = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(np.float32)
    mf = m.astype(np.float32)
    solid = C < ink_black
    # ベタの際は、縁の中間調が closing では消えない（ベタは太いので）。そこを地とみなすと、中間調の画素が紙の白まで
    # 持ち上がって、ベタの縁が内側へ入る（ベタの中の白が広がる。実測 0.2px）。ベタから SOLID_RAMP px は地の推定から外す。
    # 外すのは、すぐ外に明るい地がある所だけ。黒の中に粒が散る暗い面（b11 の髪）は、どの画素も黒から 3px 以内にあり、
    # 全部を外すと、地が遠くの明るい値で埋まって面ごと持ち上がり、黒い髪がインクでなくなる
    near = ndi.binary_dilation(solid, iterations=1)
    light = ndi.binary_dilation((C >= T_FULL) & ~near, iterations=SOLID_RAMP - 1)
    V = ndi.binary_dilation(C - mf > depth, iterations=1) | near | (ndi.binary_dilation(solid, iterations=SOLID_RAMP) & light)
    bright = gray[gray >= 215]
    paper = float(np.median(bright)) if bright.size >= 100 else 255.0
    # 黒い面の中の細い明るい筋（ベタの中の白い線。幅 3px 未満で、取り除くと T_NONE より暗い面が残るもの）は、
    # 灰色の地ではない。地とみなすと、筋そのものの明るさ（中央値で均されて 60〜130）が地になり、白い線が紙の白まで
    # 持ち上がって、倍の幅に太る（幅 1.4px の線が 2.8px。ots_anko_f030 の服のひだ）。筋に挟まれた黒い面も、closing で
    # 筋の明るさに埋まって「灰色の地の上の線」に見える。筋は紙の白とみなして（持ち上げない）、まわりもその値で埋める
    op = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(np.float32)
    streak = (mf - op > depth) & (op <= T_NONE)
    C = np.where(streak, paper, C).astype(np.float32)
    V &= ~streak
    if V.all():
        T = np.full(C.shape, 255.0, np.float32)
    else:
        iy, ix = ndi.distance_transform_edt(V, return_distances=False, return_indices=True)
        T = C[iy, ix]
    # 粒は、中央値を掛ける前の濃さで見る（細かい網点は、中央値で均されて消える）
    grain = ((C - g8.astype(np.float32) > np.maximum(20.0, 0.12 * C)) & ~solid).astype(np.float32)
    box = lambda v: cv2.boxFilter(v, -1, (25, 25), borderType=cv2.BORDER_REFLECT)
    tx = box(np.abs(np.diff(grain, axis=1, prepend=grain[:, :1])))
    ty = box(np.abs(np.diff(grain, axis=0, prepend=grain[:1])))
    tex = np.clip(2.0 * cv2.GaussianBlur((np.minimum(tx, ty) >= 0.16).astype(np.float32), (0, 0), 5.0), 0.0, 1.0)
    return T, tex, paper


def small_islands(ink):
    """小さなインクの島（70 画素未満で、縦横とも 13px 未満）。トーンの粒か、打たれた点や短い線。
    戻り値: (島のマスク, ラベル画像, 島のラベル番号)"""
    lab, n = ndi.label(ink, structure=np.ones((3, 3)))
    if not n:
        return np.zeros_like(ink), lab, np.zeros(0, int)
    idx = np.arange(1, n + 1)
    area = ndi.sum_labels(ink, lab, idx)
    extent = np.array([max(s[0].stop - s[0].start, s[1].stop - s[1].start) for s in ndi.find_objects(lab)])
    ids = idx[(area < 70) & (extent < 13)]
    return np.isin(lab, ids), lab, ids


def island_ground(g, ink, B, sigma=3.0):
    """小さな島ごとの地の明るさ。戻り値: (ラベル画像, 島のラベル番号, 地の明るさ)

    島の重心のまわり（σ=sigma px のガウス重み）で、線やベタと、その島自身（どちらも縁 2px まで）を除いた画素の、
    ぼかす前の濃さの平均。ほかの島は含める: 砂目や網点のトーンでは粒の多くがインクになるので、粒を除いて測ると
    粒のあいだの白だけが残り、トーンを白地と誤る。その島自身を除くのは、白地に 1 本だけある短い線（口など）を
    自分の暗さでトーンと誤らないため。"""
    isl, lab, ids = small_islands(ink)
    free = ~ndi.binary_dilation(ink & ~isl, iterations=2)
    H, W = g.shape
    R = int(3 * sigma)
    out = np.empty(len(ids))
    sl = ndi.find_objects(lab)
    for k, i in enumerate(ids):
        s = sl[i - 1]
        y0, y1 = max(0, s[0].start - R), min(H, s[0].stop + R)
        x0, x1 = max(0, s[1].start - R), min(W, s[1].stop + R)
        own = lab[y0:y1, x0:x1] == i
        py, px = np.nonzero(own)
        yy, xx = np.mgrid[0:y1 - y0, 0:x1 - x0]
        w = np.exp(-((yy - py.mean()) ** 2 + (xx - px.mean()) ** 2) / (2.0 * sigma * sigma))
        w = w * (free[y0:y1, x0:x1] & ~ndi.binary_dilation(own, iterations=2))
        ws = float(w.sum())
        out[k] = float((w * g[y0:y1, x0:x1]).sum()) / ws if ws > 1.0 else float(B[s].mean())
    return lab, ids, out


def local_ground(g, solid, B, sigma=3.0):
    """地の明るさ: 線やベタ（solid とその縁 2px）を除いた画素の、ぼかす前の濃さの平均（σ=sigma px）。近くに無ければ B。

    小さな島は solid に入れない（呼ぶ側で除く）。砂目や網点のトーンでは粒の多くがインクになるので、
    粒を除いて測ると粒のあいだの白だけが残り、トーンを白地と誤る。"""
    free = (~ndi.binary_dilation(solid, iterations=2)).astype(np.float32)
    wsum = cv2.GaussianBlur(free, (0, 0), sigma)
    return np.where(wsum > 0.03, cv2.GaussianBlur(g * free, (0, 0), sigma) / np.maximum(wsum, 1e-6), B)


def separate_layers(gray: np.ndarray, *, line_max_width: float = 14.0, rel: float = 0.62,
                    abs_dark: float = 150.0, beta_depth: float = 5.5,
                    min_beta_area: int = 260,
                    ink_black: float = 36.0, centerline_iou: float = 0.9, profile: str = "recall"):
    """gray: uint8 (H,W)。戻り値は dict（bool マスク群と float の B）。

    profile は、白地の判定に掛からない所の細線の拾い方（PROFILES）。
    "recall"（既定）: 地を問わずに拾う。漏れが少ない。トーンの粒の並びも短い線になり、judge がまとまりごとに落とす。
    "clean": 黒に近く、片側が白い線だけを拾う。トーンの粒はほぼ出ないが、トーンの上の線や影の中の線、淡い線が漏れる。"""
    if profile not in PROFILES:
        raise ValueError(f"profile は {' / '.join(PROFILES)} のどれか: {profile!r}")
    # 滑らかな灰色の地を、紙の白にそろえる（ground_level）。以下の判定はすべて、そろえた後の画像 g に対して行う。
    # 白地と粒のある地では、g は入力と同じ
    T, tex, paper0 = ground_level(gray, line_max_width, ink_black)
    g = np.clip(gray.astype(np.float32) * flatten_gain(T, tex, paper0), 0.0, 255.0)
    # トーンのテクスチャを均す（網点は高周波。線は 2px 以上あれば残る）
    g_s = cv2.GaussianBlur(g, (0, 0), 0.8)
    g_t = cv2.GaussianBlur(g, (0, 0), 1.6)
    # 背景レベル: 細い暗部（線）を closing で消した「塗り面」
    k = int(line_max_width) | 1
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    B = cv2.morphologyEx(g_t, cv2.MORPH_CLOSE, se)
    B = cv2.GaussianBlur(B, (0, 0), 2.0)

    # インク: 背景に対して相対的に暗く、絶対的にも暗い
    thr = np.minimum(B * rel, abs_dark)
    # 濃いトーンの上では、トーン自体の暗い粒を拾わないよう「ほぼ黒」だけをインクとする
    thr = np.where(B < 120, np.minimum(thr, ink_black), thr)
    ink = g_s < thr
    # 塗り面そのものが黒い所（ベタ）は closing で残るので、絶対値で拾う。
    # 実測: ベタは中央値 0〜5、濃いトーンは 50〜70。その間で切る
    ink |= g_t < ink_black

    # 太いインク（ベタ、太い線）のすぐ横にある細い線: B は平滑化で太いインクの暗さを 5〜8px 先まで引きずるので、
    # そこでは しきい値が下がり、薄い細線が越えられない（b03: 目のすぐ上の二重の線が丸ごと落ちた）。
    # 太いインクの近くに限り、背景を「近くのインクでない画素の平均」（ぼかす前の値）で取り直して、同じ式を当てる。
    # 既に取れたインクの縁（2px 以内）は対象にしない。縁はこのあと「背景と黒の中間」で決める（ここで足すと太る）
    rim = ndi.binary_dilation(ink, iterations=2)
    for _ in range(2):
        thick = ndi.distance_transform_edt(ink) >= 2.5
        zone = cv2.dilate(thick.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))) > 0
        free = (~ndi.binary_dilation(ink, iterations=2)).astype(np.float32)
        wsum = cv2.GaussianBlur(free, (0, 0), 5.0)
        Bf = np.where(wsum > 0.03, cv2.GaussianBlur(g * free, (0, 0), 5.0) / np.maximum(wsum, 1e-6), B)
        thr_f = np.minimum(Bf * rel, abs_dark)
        thr_f = np.where(Bf < 120, np.minimum(thr_f, ink_black), thr_f)
        ink |= (g_s < thr_f) & (Bf > B + 20.0) & zone & ~rim

    # 太い塊（ベタ）の際では B が暗く引っぱられ、しきい値が下がって縁の中間調を落とす（ベタが両側で約 1px 痩せる）。
    # 背景を「近くのインクでない画素の平均」で取り直し、既に取れたインクのすぐ隣だけを同じ式で広げる
    free = (~ndi.binary_dilation(ink, iterations=2)).astype(np.float32)
    wsum = cv2.GaussianBlur(free, (0, 0), 5.0)
    Bw = np.where(wsum > 0.03, cv2.GaussianBlur(g_t * free, (0, 0), 5.0) / np.maximum(wsum, 1e-6), B)
    thr2 = 0.5 * Bw + 4.0  # 背景と黒のちょうど中間（縁がぼけていても、ここが元の縁の位置）
    thr2 = np.where(Bw < 120, np.minimum(thr2, ink_black), thr2)
    near = ndi.binary_dilation(ink, iterations=2)
    ink |= (g_s < thr2) & near
    # 幅 1px の濃い線は、均すと中間の値を越えない（芯が 55 でも g_s は 125）。白地では、ぼかす前の濃さが
    # 中間より暗い画素を、既に取れたインクから繋がっている限りたどる。これが無いと、ベタの横で拾った細い線が
    # 1〜2 画素の隙間で切れ、断片が下の斑点除去で消える（b03: 右目の上の線）
    dark = (g < thr2) & (Bw >= 215)
    ink = ndi.binary_propagation(ink, structure=np.ones((3, 3), bool), mask=ink | dark)
    # トーンの上では粒の暗さを避けて「ほぼ黒」だけを取っているので、トーンに面した線の縁が 1px 欠ける
    # （中心線がトーンと反対側へ寄り、線が細く出る）。粒を均した g_t で同じ中間の値と比べ、インクの隣だけ足す
    ink |= (g_t < 0.5 * Bw + 4.0) & (Bw < 215) & near

    # 薄い細線を先に拾う。飛び飛びにしか取れていない細い線が、ここで 1 本に繋がる
    # （先に斑点を落とすと、密に並ぶ細い線の断片が、互いの暗さのせいでトーンの粒とみなされて消える。b03: 帯の線）
    # その前に、幅のある淡い線（幅 3〜5px で、濃さが地の 2〜3 割。ぼけた背景の線。灰色の地では、地に埋もれていた線）を拾う。
    # 均した濃さはインクのしきい値に届かず、σ=1px の尾根では幅が広すぎて弱く出る。σ=2px の尾根に、同じ基準を当てる。
    # 屋根や柵のように格子になっていることが多いので、枝分かれで切って 1 本ずつ見る。
    # σ=1px より先に拾う（後にすると、σ=1px が拾った断片のまわりの「輪」とみなして捨ててしまう）
    ink |= faint_lines(g, ink, B, min_len=12, bridge=False, split=True, ridge=ridge_strength(g, 2.0))
    ridge = ridge_strength(g)
    ink |= faint_lines(g, ink, B, bridge=False, ridge=ridge)

    # トーン上の斑点（小さな島）を落とす。白地の小さな島は、1〜2 画素でも点として残す（点ストロークになる）。
    # 地の明るさは B ではなく、島のまわりを狭く測る（island_ground）。B はベタの横で暗くなり、白地の点をトーン上と誤る。
    # 範囲を狭く取るのは、太い線に沿った幅 5px ほどのトーンの帯を、まわりの白地で薄めないため
    lab, ids, ground = island_ground(g, ink, B)
    ink &= ~np.isin(lab, ids[ground < 215])

    # 白地に孤立した濃い画素（そばかす、目の下の点、短い点線）。薄い線を拾ったあとに足す
    # （先に足すと、線の上に飛び飛びのインクができて、薄い線の検出が「インクを取り巻く輪」とみなして捨てる）
    # 太い線に沿った細いトーンの帯（幅 5px ほどの網点）は、まわりの白地のせいで Bw が 215 を越える。孤立した点は、
    # 地の明るさをもっと狭い範囲（σ=3px。点そのものも含めた、インクでない画素の平均）で見て、白地のものだけを足す
    ink |= dark & ((local_ground(g, ink & ~small_islands(ink)[0], B) >= 215) | ndi.binary_dilation(ink, structure=np.ones((3, 3), bool)))
    # 薄れていくトーンの端（粒が疎らで、地の平均は白地と変わらない）では、粒が点として残る。12 画素以下の島のうち、
    # 縦横 11px の窓に同じような島がほかに 3 個以上あるものは粒とみなして落とす（打たれた点はこれより疎ら。
    # b03 の目の下の 4 個は 6〜10px 離れている）
    lab, n = ndi.label(ink, structure=np.ones((3, 3)))
    if n:
        idx = np.arange(1, n + 1)
        tiny = idx[ndi.sum_labels(ink, lab, idx) <= 12]
        if len(tiny):
            cy, cx = (np.round(v).astype(int) for v in np.array(ndi.center_of_mass(ink, lab, tiny)).T)
            pts = np.zeros(ink.shape, np.float32)
            pts[cy, cx] = 1.0
            crowd = cv2.boxFilter(pts, -1, (11, 11), normalize=False, borderType=cv2.BORDER_CONSTANT)[cy, cx] - 1.0 >= 3.0
            ink &= ~np.isin(lab, tiny[crowd])

    # もう一度、薄い細線を拾う。粒を落としたあとなので、インクとして残っているのは白地の線と点だけ:
    # 飛び飛びに取れた線の隙間をここで埋める。斑点として落ちた断片（密に並ぶ線の濃い所）は、線ごと拾い直される。
    # 落とした粒のあいだの筋（3 つ叉や鉤形）を拾わないよう、折れも枝分かれも無い 8px 以上の塊に限る
    ink |= faint_lines(g, ink, B, min_len=8, bend_max=0.0, bend_free=0, ridge=ridge)

    # 白地の判定に掛からない所の細線を拾う（ハッチング、トーンと線に挟まれた狭い白地の線。recall ではトーンの上の線と
    # 影の中の線も）。粒の除去のあとに拾う（先に拾うと、まわりの地が暗いので斑点として落ちる）。
    # 小さな島はインクとみなさずに探す: 線の濃い所だけが飛び飛びに取れていても、断片ごと 1 本の塊として長さと形を見る。
    # recall: 前段では検出漏れのほうが問題なので、線と粒を見分ける条件は緩く取る（トーンの粒が並んだ筋も短い線として出る）
    thin = faint_lines(g, ink & ~small_islands(ink)[0], B, bend_max=0.08, ridge=ridge, **PROFILES[profile])
    # この段で初めてインクになった画素（judge に見せる「質感かもしれない短い線」の目印。trace_v3.texture_candidates）。
    # clean ではトーンの粒を拾わないので、目印を付けない（judge に見せるまとまりは出ない）
    added = thin & ~ink if profile == "recall" else np.zeros_like(ink)
    ink |= thin

    # ベタ: 局所幅が depth 以上の芯から、インク内を測地膨張。
    # 芯はヒステリシスで取る（depth 以上の種に連結した depth_lo 以上の部分）。
    # 境界ぎりぎりの太線が「線／ベタ」で細切れに切り替わるのを防ぐ。
    edt = ndi.distance_transform_edt(ink)
    seed = edt >= beta_depth
    slab, sn = ndi.label(seed)
    if sn:
        sarea = ndi.sum_labels(seed, slab, np.arange(1, sn + 1))
        seed &= np.isin(slab, np.arange(1, sn + 1)[sarea >= 12])
    lo = edt >= beta_depth * 0.72
    llab, ln = ndi.label(lo)
    core = np.isin(llab, np.unique(llab[seed])) & lo if ln else seed
    beta = core.copy()
    st = np.ones((3, 3), bool)
    for _ in range(int(round(beta_depth)) + 1):
        beta = ndi.binary_dilation(beta, structure=st) & ink
    # 輪郭を整える（線の付け根の食い込みを丸める）
    beta = ndi.binary_opening(beta, structure=cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)).astype(bool)) | core
    blab, bn = ndi.label(beta)
    if bn:
        barea = ndi.sum_labels(beta, blab, np.arange(1, bn + 1))
        beta &= np.isin(blab, np.arange(1, bn + 1)[barea >= min_beta_area])

    # 方針: 1 本の中心線で表現できるなら線、できないならベタ。
    # 太い塊ごとに「滑らかな線幅の中心線ストロークで描いたらどうなるか」を再構成し、
    # 元の形と十分一致（IoU）するときだけ線に戻す。角張った形・幅が不規則な形はベタのまま。
    # 太い所（半径 R_FAT の円が入る所）は、ペンの線ではなく塗った面なので、判定に掛けずベタのままにする。
    # 以前は塊ごとの平均の太さで見ていた。髪や服の黒い面は、細い所（毛先・太い輪郭線）が繋がっていて平均が下がり、
    # 塊ごと線になって、半径 20〜40 の線で描かれた（中の白抜きの形が、太い線の包絡で決まり、崩れる）
    fat = beta & (ndi.distance_transform_edt(edt < R_FAT) <= R_FAT + 0.5)
    blab, bn = ndi.label(beta & ~fat)
    for i, sl in enumerate(ndi.find_objects(blab), start=1):
        comp = blab[sl] == i
        sk = skeletonize(comp)
        ys, xs = np.nonzero(sk)
        if len(ys) < 8:
            continue
        e = edt[sl]
        rv = e[sk]
        r_mean = float(rv.mean())
        if len(rv) / (2.0 * r_mean) < 4.0:
            continue  # 細長くない塊は最初からベタ
        # 骨格に沿って線幅を均したもの（= ペンの滑らかな強弱で描ける太さ）
        skf = sk.astype(np.float32)
        num = cv2.GaussianBlur(e.astype(np.float32) * skf, (0, 0), 7.0)
        den = cv2.GaussianBlur(skf, (0, 0), 7.0) + 1e-6
        r_s = (num / den)[sk]
        recon = np.zeros(comp.shape, np.uint8)
        for x, y, r in zip(xs, ys, r_s):
            cv2.circle(recon, (int(x), int(y)), int(round(r - 0.5)), 1, -1)
        recon = recon > 0
        iou = (recon & comp).sum() / max((recon | comp).sum(), 1)
        if iou >= centerline_iou:
            beta[sl][comp] = False

    # トーン: インクでなく、地が中間の濃さの所。滑らかな灰色の地は g では白になっているので、そろえる前の地でも見る
    Bt = np.minimum(B, T)
    tone = (~ink) & (Bt < 215) & (Bt >= 60)
    # 被覆率: その画素がどれだけインクか（0〜1）。線幅をサブピクセルで測るのに使う。
    # トーンの上では粒を均した g_t を使う（ぼかしても断面の積分＝線幅は変わらない）
    # 背景は「近くのインクでない画素の平均」で取り直す（B はベタの近くで暗く引っぱられるため）
    free = (~ndi.binary_dilation(ink, iterations=2)).astype(np.float32)
    wsum = cv2.GaussianBlur(free, (0, 0), 5.0)
    Bw = np.where(wsum > 0.03, cv2.GaussianBlur(g_t * free, (0, 0), 5.0) / np.maximum(wsum, 1e-6), B).astype(np.float32)
    # 小さな点のインクの量は、この背景（近くの平均）に対して測る。下の取り直しは線幅のためのもので、
    # 点に使うと、薄いトーンの粒のインクの量も増えて、粒が点ストロークになる（b32 で点が 59 → 119 個）
    den = np.maximum(Bw - 8.0, 20.0)
    cov_dot = np.where(Bw >= 215, np.clip((Bw - g_s) / den, 0, 1), np.clip((Bw - g_t) / den, 0, 1)).astype(np.float32)
    # 紙の白（インクから離れた明るい画素の中央値）
    bright = (free > 0) & (g_t >= 215)
    paper = float(np.median(g_t[bright])) if int(bright.sum()) >= 100 else 255.0
    # 白地で細い線が密に並ぶ所は、線の縁の中間調が平均を下げて、線が細く測られる（b03 の帯: 白 237 に対して 217〜230）。
    # 近くのいちばん明るい画素（縦横 5px）を均したものと比べて、明るいほうを取る
    Wd = cv2.GaussianBlur(cv2.dilate(g_s, np.ones((5, 5), np.uint8)), (0, 0), 2.0)
    # 地を問わずに拾った細線のまわりも、両脇が白ければ同じ（ハッチング: 平均は線で暗いが、線の両脇は白い）。
    # トーンの上の線は、トーンの平均のまま測る
    Bw = np.where((Bw >= 215) | (ndi.binary_dilation(thin, iterations=3) & (Wd >= 215)), np.maximum(Bw, np.minimum(Wd, paper)), Bw)
    # ベタの中の細い白抜き（幅 2〜3px。近くにインクでない画素が無い）は、紙の白に対する濃さで測る。
    # B はここでは黒なので、B を背景にすると白抜きの中間調がすべて「白」になり、白抜きが太る（b03 の髪）
    # B が黒とは限らない: 白抜きそのものが B を持ち上げる（幅 1.5px の線のまわりで 70〜110）。ベタに挟まれた隙間
    # （幅 6px 以下）も同じに扱う。B を背景にすると、明るさ 45 から上が「白」になり、幅 1.4px の線が 4〜5px の白抜きになる
    between = ndi.binary_closing(beta, structure=cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)).astype(bool))
    # 白い筋が何本か並ぶ所（黒い面の中の、幅 10〜20px の筋の束）も同じ: 筋のあいだの細い黒（幅 2〜5px）は、B（筋で 60〜70 に
    # 持ち上がる）に対して測ると被覆率が 0.2〜0.3 しかなく、束の全体が 1 つの白抜きになって、黒は細い線でしか描かれない
    # （b10 の髪）。近くにインクでない画素が無い所に限るので、ベタに挟まれた濃いトーン（インクでない画素がある）は変わらない
    wide = cv2.morphologyEx(beta.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))) > 0
    Bw = np.where((wsum <= 0.03) & ((B < 60) | between | wide), paper, Bw).astype(np.float32)
    # ベタのそば（4px 以内）の白: インクから 2px 離れた画素が少なく（幅 5〜9px のハイライトでは芯の 1〜4px だけ）、均した明るさ
    # （g_t）は両側の黒で下がっているので、その平均は 170〜215 になる。背景が 215 を切ると、被覆率は均した画像で測られ、
    # しきい値も下がって、白抜きが片側 0.3〜0.5px 太り、角が丸まる（塗りの縁が、入力の明るさ 50〜90 の所に来る）。
    # ベタのそばに限り、背景を、ぼかす前の明るさの平均と、近くの白い面（幅 3px 以上。3x3 の最小値が白）の明るさで取り直す。
    # 画像全体でぼかす前の平均に変えると、薄い粒のトーンの上の線が白地の線として測られて太る（b24 の格子柄で breaks が 13 増えた）
    near_beta = cv2.dilate(beta.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
    Bn = np.maximum(Bw, np.where(wsum > 0.03, cv2.GaussianBlur(g * free, (0, 0), 5.0) / np.maximum(wsum, 1e-6), Bw))
    Bn = np.where(Bn >= 215, np.maximum(Bn, np.minimum(Wd, paper)), Bn)
    flat = cv2.dilate(cv2.erode(g, np.ones((3, 3), np.uint8)), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    Bn = np.where(flat >= 215, np.maximum(Bn, np.minimum(flat, paper)), Bn)
    Bw = np.where(near_beta, Bn, Bw).astype(np.float32)
    den = np.maximum(Bw - 8.0, 20.0)
    cov = np.where(Bw >= 215, np.clip((Bw - g_s) / den, 0, 1), np.clip((Bw - g_t) / den, 0, 1)).astype(np.float32)
    # ベタの縁は、ぼかす前の濃さで決める。均した g_s では、細い白抜きが痩せて切れる（幅 1.4px の白い線: 芯が 194 → 131）。
    # まっすぐな縁の位置は、ぼかしても変わらない。ベタから離れたトーンの上は、粒を均した被覆率のまま
    # ベタのそばでは、背景が 215 に届かなくても、ぼかす前の濃さで決める。背景を取り直しても 215 に届かない所（細い灰色の筋。
    # 近くのインクでない画素が少し離れた所にしか無い）を均した画像で測ると、背景だけが上がって、筋が丸ごとインクになる
    # （p1-5 の髪のハイライト。幅 2px、芯 199 の筋が消えた）
    cov_e = np.where((Bw >= 215) | near_beta, np.clip((Bw - g) / den, 0, 1), cov).astype(np.float32)
    # ベタの形は、被覆率 0.5 の等高線で決める（塗りの縁と同じ基準。betafit.fill_strokes）。マスクもそれに合わせる:
    # ベタの際の、被覆率 0.5 以上の画素はベタに入れ、ベタの中の、被覆率 0.5 未満の明るい画素（白い線、ハイライトの縁）は抜く。
    # 基準が食い違うと、塗りには無い白抜きのまわりに輪郭の線だけができる（細い灰色の線を囲む太い輪）。
    # 1〜2 画素の抜けは、黒い面のむらなので抜かない
    grow = ~ink & (cov_e >= 0.5)
    add = ndi.binary_dilation(beta) & grow
    # ベタに挟まれた隙間では、インクのマスクは「ほぼ黒」だけを取っているので、細い白抜きが両側で 1px ずつ広い。3px まで詰める
    add |= ndi.binary_dilation(beta | add, iterations=2, mask=grow & between) & ~beta
    cut = beta & (cov_e < 0.5) & (g_s >= BETA_CUT_MIN)
    clab, cn = ndi.label(cut, structure=np.ones((3, 3), bool))
    if cn:
        cidx = np.arange(1, cn + 1)
        cut &= np.isin(clab, cidx[ndi.sum_labels(cut, clab, cidx) >= 3])
    if add.any() or cut.any():
        ink = (ink | add) & ~cut
        beta = (beta | add) & ~cut
        edt = ndi.distance_transform_edt(ink)
    line = ink & ~beta
    # ベタの縁を決める量（betafit.fill_strokes が 0.5 の等高線を取る）。ふつうは被覆率そのもの。地も暗い所
    # （濃いトーンの中のベタ。b11 の髪）では、被覆率は地に対する濃さなので、黒い画素でも 0.5 に届かず、塗りに白抜きが開く。
    # ベタの中では、黒い画素（均した明るさが BETA_CUT_MIN より暗い）を、被覆率によらずインクとする（上の cut と同じ基準）
    solid = np.where(beta, np.maximum(cov_e, np.clip(0.5 + (BETA_CUT_MIN - g_s) / 40.0, 0.0, 1.0)), cov_e).astype(np.float32)
    return {"ink": ink, "beta": beta, "line": line, "tone": tone, "B": B, "edt": edt, "g_s": g_s, "cov": cov, "cov_dot": cov_dot, "Bw": Bw, "added": added,
            "ground": T, "solid": solid}


def layer_preview(layers) -> np.ndarray:
    """白=紙, 黒=線, 赤=ベタ, 水色=トーン の確認画像 (H,W,3 uint8, RGB)。"""
    H, W = layers["ink"].shape
    out = np.full((H, W, 3), 255, np.uint8)
    out[layers["tone"]] = (190, 225, 240)
    out[layers["beta"]] = (215, 60, 50)
    out[layers["line"]] = (0, 0, 0)
    return out


if __name__ == "__main__":
    import sys
    from PIL import Image
    src, dst = sys.argv[1], sys.argv[2]
    gray = np.asarray(Image.open(src).convert("L"))
    L = separate_layers(gray)
    Image.fromarray(layer_preview(L)).save(dst)
    print({k: int(v.sum()) for k, v in L.items() if v.dtype == bool})
