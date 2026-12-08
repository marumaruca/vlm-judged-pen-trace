#!/usr/bin/env python3
"""strokes.json を CLIP STUDIO PAINT の .clip に書き出す（人が確認・修正するための受け渡し形式）。

レイヤー構成（上から）:
  重ね書き   ベクター。インク溜まりなどを補う小ストローク（tag detail）。非表示にすれば線だけの見え方になる
  ベタ輪郭   ベクター。ベタの輪郭の線（tag beta_edge）
  線         ベクター。線ストローク（line / tone_edge）
  ベタ塗り   ラスター。ベタの塗り（黒、濃さは不透明度）。入力の黒をそのまま写した画像で、縁も、中の白い線やハイライトも画素単位
  トーン     ラスター。線とベタを取り除いた残りの濃淡（黒、濃さは不透明度。紙の白は透明）
  元絵       ラスター。入力画像（--image を渡すか、JSON の image.source が読めるとき）

「ベタ塗り」と「トーン」は paint.py が入力画像とストロークから作る。同じ内容を、.clip と同じ場所に画像でも書く
（strokes.clip なら tone.png と beta.png、strokes_final.clip なら tone_final.png と beta_final.png）。
入力画像が読めないときは「トーン」は無く、「ベタ塗り」は塗りの閉ストロークを描いたもの（2 値。縁は同じ位置）になる。
塗りの閉ストローク（beta_contour / beta_hole）はベクターとしては書き出さない（ベタの形は「ベタ塗り」が持つ。
「ベタ輪郭」の線は、その縁の内側に収まる）。
vendor/clipvec（https://github.com/nekomimianko/clipvec, MIT）を使う。

CLIP STUDIO が描く線は、指定の半径より細い。アンチエイリアス「弱」相当（AntiAlias = 1）で、半径にして約 0.6px
（b02 の 400% 表示の画面を元絵に位置合わせして測った。1189 断面で、直径 2〜4px の線の幅は 2r − 1.0px、線の中心のずれは 0.01px。
半径を 0.6px 引いた自前の描画が、画面の線と面積比 0.97 で一致する）。.clip に書く半径は r + 0.6（CSP_RADIUS_OFFSET）にして、
描かれる幅を 2r に合わせる。JSON の r は変えない。

ブラシのアンチエイリアスは「弱」相当（BrushStyle.AntiAlias = 1）にする。clipvec の雛形は 3（強）で、
CLIP STUDIO では縁がぼけて、線が指定の太さより 1px 余り細く薄く見える（b02 の画面で確認）。

Usage: python export_clip.py strokes_final.json out.clip [--image input.png] [--dpi 72] [--antialias 1]
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
CLIPVEC = HERE.parent / "vendor" / "clipvec"
sys.path.insert(0, str(HERE))

FILL_TAGS = ("beta_contour", "beta_hole")


def _clipvec():
    if str(CLIPVEC) not in sys.path:
        sys.path.insert(0, str(CLIPVEC))
    spec = importlib.util.spec_from_file_location("from_line_trace", str(CLIPVEC / "tools" / "from_line_trace.py"))
    bridge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bridge)
    from clipvec.document import ClipDocument
    from clipvec.interchange import apply_dict
    return bridge, ClipDocument, apply_dict


CSP_RADIUS_OFFSET = 0.6  # .clip に書く半径へ足す量（px）。上の説明のとおり


def export(doc, out_path, image_path=None, dpi=72.0, antialias=1):
    """doc（strokes.json の中身）を out_path に .clip として書く。戻り値: 書いたレイヤー名のリスト。"""
    from render_v3 import render
    bridge, ClipDocument, apply_dict = _clipvec()
    W, H = doc["image"]["width"], doc["image"]["height"]
    groups = [("線", [s for s in doc["strokes"] if s["tag"] not in FILL_TAGS and s["tag"] not in ("beta_edge", "detail")]),
              ("ベタ輪郭", [s for s in doc["strokes"] if s["tag"] == "beta_edge"]),
              ("重ね書き", [s for s in doc["strokes"] if s["tag"] == "detail"])]
    clip = ClipDocument.new(W, H, dpi)
    layers = []
    for name, strokes in groups:
        if not strokes and name != "線":
            continue
        sub = {"image": doc["image"], "strokes": strokes}
        L = bridge.convert(sub, "spline", 0.5, CSP_RADIUS_OFFSET, 65.0, dpi)["layers"][0]  # 0.5 = 画素中心への座標シフト
        layers.append(dict(L, name=name))
    layers[0]["id"] = clip.vector_layers()[0].layer_id
    apply_dict(clip, {"layers": layers}, replace=True)
    clip.con.execute("update BrushStyle set AntiAlias=?", (int(antialias),))
    names = [L["name"] for L in layers]

    def black(alpha):  # 黒で、濃さを不透明度に持つ画像
        rgba = np.zeros((H, W, 4), np.uint8)
        rgba[..., 3] = alpha
        return rgba

    src = image_path or doc["image"].get("source")
    im = Image.open(src) if src and Path(src).is_file() else None
    if im is not None and im.size != (W, H):
        im = None
    fills = [s for s in doc["strokes"] if s["tag"] in FILL_TAGS]
    if im is not None:
        import paint
        layers = paint.paint_layers(np.asarray(im.convert("L")), doc)
        paint.save(layers, Path(out_path).parent, paint.suffix_of(out_path))
        if fills:
            clip.add_raster_layer("ベタ塗り", black(255 - layers["beta"]))
            names.append("ベタ塗り")
        clip.add_raster_layer("トーン", black(255 - layers["tone"]))
        names.append("トーン")
        clip.add_raster_layer("元絵", np.asarray(im.convert("RGBA")))
        names.append("元絵")
    elif fills:
        clip.add_raster_layer("ベタ塗り", black(np.where(render({"image": doc["image"], "strokes": fills}) < 128, 255, 0)))
        names.append("ベタ塗り")
    clip.save(str(out_path))
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("json_path")
    ap.add_argument("out")
    ap.add_argument("--image", default=None)
    ap.add_argument("--dpi", type=float, default=72.0)
    ap.add_argument("--antialias", type=int, default=1, help="ブラシのアンチエイリアス（0〜3。既定 1）")
    a = ap.parse_args()
    doc = json.loads(Path(a.json_path).read_text(encoding="utf-8"))
    names = export(doc, a.out, a.image, a.dpi, a.antialias)
    print(f"saved {a.out}: layers {names}")


if __name__ == "__main__":
    main()
