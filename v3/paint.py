#!/usr/bin/env python3
"""塗りの層: 入力画像を、描いたストロークに合わせて「トーン」と「ベタ」の 2 枚の画像に分ける。

後段では線と塗りを別々に使う。strokes.json（線）に加えて、次の 2 枚がそろう:

  tone.png  トーン（グレースケール、白地）。入力から、描いた線とベタを取り除いた残り。
            線とベタがあった所は、まわりの地の濃さで埋めてある（線の縁の中間調も一緒に取り除く）。
            広いベタの下は、まわりのトーンを滑らかに繋いだ推定で、入力に根拠は無い（ベタを重ねれば見えない）。
            ストロークにならなかったもの（淡すぎる線、トーンの粒、濃淡のむら）は、ここに残る。
  beta.png  ベタ（グレースケール、白地に黒）。ベタの塗りの範囲で、入力の黒がどれだけ乗っているか。
            縁の中間調も、ベタの中の白い線やハイライトも、入力のまま（画素単位）。

決め方は「トーンの上にベタを重ねると、ベタの範囲では入力に戻る」こと:
    入力 = トーン × (1 − ベタの濃さ)
トーンは描いた結果（ストロークと塗り）から決めるので、judge でストロークを落とすと、落とした線はトーンに戻る。

Usage: python paint.py input.png strokes.json [out_dir]   （out_dir に tone.png と beta.png を書く。既定は JSON と同じ場所）
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent))
import longfit  # noqa: E402

FILL_TAGS = ("beta_contour", "beta_hole")
FRINGE = 6       # 線の縁の中間調を探す幅（px）。縁のやわらかい絵では、淡い裾が線から 5〜6px まで続く
FRINGE_DARK = 2.5  # 縁の坂とみなす、1 画素外側との濃さの差の下限
FRINGE_NOISE = 4.0  # 地がざらついている所では、坂とみなす差を「ざらつきの大きさ × これ」まで上げる
BETA_ZONE = 5    # ベタの塗りの縁から、ベタの層に入れる幅（px）。縁の中間調（塗りの縁は被覆率 0.5 の所にあり、坂はその外へ続く）
DEEP = 5         # 取り除いた範囲の縁からこれより奥は、いちばん近い値ではなく、まわりを滑らかに繋いで埋める（px）


def blend_fill(t, hole, smooth=3.0, rounds=3):
    """hole の画素を、まわりの値を滑らかに繋いで埋める。解像度を半分ずつ落として平均し、粗いほうから戻す。

    近くに値のある所はその値に、遠い所は広い範囲の平均になる。まわりに値が無ければ白。"""
    vs, ws = [np.where(hole, 0.0, t).astype(np.float32)], [(~hole).astype(np.float32)]
    while ws[-1].min() < 1.0 and min(ws[-1].shape) > 1:
        size = ((ws[-1].shape[1] + 1) // 2, (ws[-1].shape[0] + 1) // 2)
        vs.append(cv2.resize(vs[-1], size, interpolation=cv2.INTER_AREA))
        ws.append(cv2.resize(ws[-1], size, interpolation=cv2.INTER_AREA))
    out = np.where(ws[-1] > 0, vs[-1] / np.maximum(ws[-1], 1e-6), 255.0).astype(np.float32)
    for v, w in zip(vs[-2::-1], ws[-2::-1]):
        out = v + (1.0 - w) * cv2.resize(out, (w.shape[1], w.shape[0]), interpolation=cv2.INTER_LINEAR)
    for _ in range(rounds):
        out = np.where(hole, cv2.GaussianBlur(out, (0, 0), smooth), t)
    return out.astype(np.float32)


def fill_holes(g, mask, smooth=1.2, rounds=2):
    """mask の画素を、外側の値で埋める。埋めた中だけを均す（外側は動かさない）。

    縁から DEEP 画素までは、外側のいちばん近い画素の値で埋める。線の両側で地が違っても、境目は線の芯の下に来る。
    それより奥（広いベタの内側）は、まわりを滑らかに繋ぐ。いちばん近い値で埋めると、ベタの中の小さな灰色
    （髪のハイライト、耳の中）の値が、ベタ全体にモザイク状に広がる。"""
    if not mask.any():
        return g.copy()
    if mask.all():
        return np.full(g.shape, 255.0, np.float32)
    depth, (iy, ix) = ndi.distance_transform_edt(mask, return_indices=True)
    # 埋める値は、いちばん近い 1 画素ではなく、そのまわり 5x5 の（mask の外の）平均。縁の坂を追って止まった画素は、
    # たまたま明るい画素に偏る（外隣より暗くない所で止まるので）。1 画素の値で埋めると、線の下が地より明るくなる
    box = lambda a: cv2.boxFilter(a.astype(np.float32), -1, (5, 5), normalize=False, borderType=cv2.BORDER_REFLECT)
    near = box(np.where(mask, 0.0, g)) / np.maximum(box(~mask), 1.0)
    t = near[iy, ix]
    for _ in range(rounds):
        t = np.where(mask, cv2.GaussianBlur(t, (0, 0), smooth), g)
    deep = depth > DEEP
    if deep.any():
        t = blend_fill(t, deep)
    return t.astype(np.float32)


def paint_layers(gray, doc):
    """戻り値: {"tone": uint8 (H,W) 白地のトーン, "beta": uint8 (H,W) 白地に黒のベタ, "paper": 紙の白}"""
    g = np.asarray(gray, np.float32)
    H, W = g.shape
    lines = [s for s in doc["strokes"] if s["tag"] not in FILL_TAGS]
    fills = [s for s in doc["strokes"] if s["tag"] in FILL_TAGS]
    drawn = longfit.raster(lines, (H, W), ss=3, fill=False) > 0.05
    fill = longfit.raster(fills, (H, W), ss=3) >= 0.5 if fills else np.zeros((H, W), bool)
    st = np.ones((3, 3), bool)
    ink = ndi.binary_dilation(drawn | fill, structure=st)
    # 線の縁の中間調も取り除く。描いた範囲から 1 画素ずつ外へ広げ、その外隣より暗い画素（まだ縁の坂の途中）だけを足す。
    # 外隣と同じ濃さになったら止める: ベタの中の灰色のハイライトや、線のすぐ隣の濃いトーンは、坂ではなく面なので残る。
    # 外隣が無い画素（描いた範囲に挟まれた 1〜2 画素の隙間。ベタの中の、黒より少し明るい筋）は、離れた地より暗ければ足す。
    # 坂とみなす差は、地のむら（線から離れた所での、σ=3px でぼかした値との差）に合わせる。なめらかな地では小さな差まで追い、
    # 縁のやわらかい絵の淡い裾（1 画素あたり 3〜4 階調の坂が 5〜6px 続く）を取り切る。むらや粒のある地では、むらを坂と取り違えない
    wide = ndi.binary_dilation(ink, structure=st, iterations=FRINGE)
    ref = fill_holes(g, wide)
    rough = np.abs(g - cv2.GaussianBlur(g, (0, 0), 3.0))
    box = lambda a: cv2.boxFilter(a.astype(np.float32), -1, (21, 21), borderType=cv2.BORDER_REFLECT)
    seen = box(~wide)
    rough = fill_holes(box(np.where(wide, 0.0, rough)) / np.maximum(seen, 1e-6), seen < 0.1, smooth=4.0)
    step = np.maximum(FRINGE_DARK, FRINGE_NOISE * rough)
    remove = ink.copy()
    for _ in range(FRINGE):
        band = ndi.binary_dilation(remove, structure=st) & ~remove
        out = cv2.dilate(np.where(remove | band, 0.0, g).astype(np.float32), np.ones((3, 3), np.uint8))
        add = band & (g < np.where(out > 0, out, ref) - step)
        if not add.any():
            break
        remove |= add
    tone = fill_holes(g, remove)
    bright = g[g >= 215]
    paper = float(np.median(bright)) if bright.size >= 100 else 255.0
    # ベタ: 塗りの範囲とその縁で、トーンに対して入力がどれだけ黒いか
    beta = np.zeros((H, W), np.float32)
    if fill.any():
        # 取り除いた画素のうち、塗りの近くにあるもの（塗りの縁の中間調と、塗りに挟まれた筋）
        zone = remove & (ndi.distance_transform_edt(~fill) <= BETA_ZONE)
        black = min(float(np.median(g[fill])), 40.0)
        beta = np.where(zone, np.clip((tone - g) / np.maximum(tone - black, 1.0), 0.0, 1.0), 0.0)
        beta[fill & (tone - black < 12.0)] = 1.0  # 地も黒い所（濃いトーンの中のベタ）は、塗りの範囲をそのままベタにする
    # トーンは紙の白を 255 にそろえる。紙の白とほぼ同じ所（2% 未満）は、何も無い所として 255 にする
    dens = np.clip(1.0 - tone / paper, 0.0, 1.0)
    dens[dens < 0.02] = 0.0
    return {"tone": np.round(255.0 * (1.0 - dens)).astype(np.uint8),
            "beta": np.round(255.0 * (1.0 - beta)).astype(np.uint8), "paper": paper}


def suffix_of(path):
    """ストロークのファイル名に合わせた、塗りの層の画像の名前の尾: strokes.* → ""、strokes_final.* → "_final"、ほかは "_<名前>" """
    stem = Path(path).stem
    return stem[len("strokes"):] if stem.startswith("strokes") else "_" + stem


def save(layers, out_dir, suffix=""):
    """tone<suffix>.png と beta<suffix>.png を書く"""
    out_dir = Path(out_dir)
    Image.fromarray(layers["tone"]).save(out_dir / f"tone{suffix}.png")
    Image.fromarray(layers["beta"]).save(out_dir / f"beta{suffix}.png")


def composite(layers, doc):
    """トーン・ベタ・線を重ねた画像（uint8）。入力と見比べる確認用"""
    H, W = layers["tone"].shape
    lines = [s for s in doc["strokes"] if s["tag"] not in FILL_TAGS]
    cov = longfit.raster(lines, (H, W), ss=4, fill=False)
    out = layers["tone"].astype(np.float32) * (layers["beta"].astype(np.float32) / 255.0) * (1.0 - cov)
    return np.round(out).astype(np.uint8)


def main():
    img, js = sys.argv[1], Path(sys.argv[2])
    out_dir = Path(sys.argv[3]) if len(sys.argv) > 3 else js.parent
    doc = json.loads(js.read_text(encoding="utf-8"))
    layers = paint_layers(np.asarray(Image.open(img).convert("L")), doc)
    save(layers, out_dir, suffix_of(js))
    print(f"saved tone{suffix_of(js)}.png, beta{suffix_of(js)}.png in {out_dir} (paper={layers['paper']:.0f})")


if __name__ == "__main__":
    main()
