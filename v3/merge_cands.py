#!/usr/bin/env python3
"""VLM 統合: 「この 2 片は同じ 1 本か」を VLM に選ばせ、選ばれた組だけを当てはめ検証つきで統合する。

役割分担（方針 3）:
  * 座標は決定的トレーサのストローク（ベクターの足場）から取る。VLM は座標を書かない。
  * VLM が答えるのは意味の判断だけ: 途切れは「同じ線のかすれ・描き損じ」か、
    「別の物体に遮られて切れた／別の線」か。前者だけ merge に番号を書く。
  * 統合は 1 本の滑らかなスプラインで両方を通せるときだけ成立する。通せなければ却下して報告する。

候補にするのは、自動統合（longfit.merge_pass）が繋がなかった組:
  - 端どうしが接しているが、角度が大きい／端の種類が「画像側の切れ目」（入り抜き・止め）だった組
  - 隙間（45px まで）を挟んで一直線に並ぶ組

Usage:
  python merge_cands.py input.png outdir           # merge_cands.json と merge_atlas.png を作る
  python merge_cands.py input.png outdir --check   # apply_ops 後: 統合された線の確認画像 merge_check.png（人向け）
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
import longfit  # noqa: E402
from trace_v3 import catmull_rom_pts, fit_catmull_rom  # noqa: E402

LINE_TAGS = ("line", "beta_edge")  # 輪郭の線も「同じ 1 本か」の対象（重ね書きの小ストローク detail は対象外）


def dense_of(s):
    return longfit.dense_of(s, catmull_rom_pts)


def find_candidates(doc, max_gap=45.0, max_dev=55.0, limit=24, skip=()):
    """skip: 候補にしないストロークの id。質感のまとまり（candidates.json の textures）の線を渡す。
    入れたままだと、トーンの粒の筋どうしの組が上位を占めて、本当に切れている線の組が押し出される
    （実測: 50 枚平均で 24 組中 3.9 組、b08 は 24 組すべて）。"""
    ends = []
    for s in doc["strokes"]:
        if s["tag"] not in LINE_TAGS or s.get("closed") or s.get("len", 0) < 8 or s["id"] in skip:
            continue
        arr = dense_of(s)
        if len(arr) < 4:
            continue
        r = float(np.median(arr[:, 2]))
        for e in (0, 1):
            pos, t = longfit.end_info(arr, e, r)
            ends.append({"sid": s["id"], "end": e, "pos": pos, "t": t, "r": r, "len": s["len"], "kind": s["ends"][e],
                         "group": s.get("beta_group") if s["tag"] == "beta_edge" else None})
    if len(ends) < 2:
        return []
    tree = cKDTree(np.array([e["pos"] for e in ends]))
    cands = []
    for a, b in tree.query_pairs(max_gap):
        A, B = ends[a], ends[b]
        if A["sid"] == B["sid"] or max(A["len"], B["len"]) < 25:
            continue
        if A["group"] is not None and A["group"] == B["group"]:  # 同じベタの辺どうしは角で分けたもの
            continue
        rr = max(A["r"], B["r"])
        if rr / max(min(A["r"], B["r"]), 0.4) > 2.5:
            continue
        d = float(np.linalg.norm(B["pos"] - A["pos"]))
        dev = math.degrees(math.acos(float(np.clip(-(A["t"] @ B["t"]), -1, 1))))
        if dev > max_dev:
            continue
        if d > 3.0 + rr:
            u = (B["pos"] - A["pos"]) / d
            if A["t"] @ u < 0.88 or -(B["t"] @ u) < 0.88:
                continue
        cands.append((dev + 1.2 * d, a, b, d, dev))
    used, out = set(), []
    for score, a, b, d, dev in sorted(cands):
        if a in used or b in used:
            continue
        used.add(a); used.add(b)
        A, B = ends[a], ends[b]
        out.append({"mid": len(out) + 1, "a": [A["sid"], A["end"]], "b": [B["sid"], B["end"]],
                    "gap": round(d, 1), "dev": round(dev, 1), "kinds": [A["kind"], B["kind"]],
                    "at": [round(float((A["pos"][0] + B["pos"][0]) / 2), 1), round(float((A["pos"][1] + B["pos"][1]) / 2), 1)]})
        if len(out) >= limit:
            break
    return out


def make_atlas(image_path, doc, cands, out_path, crop=110, zoom=2, cols=4):
    """候補ごとに [元絵 | 元絵＋2 片の中心線（赤・青）] のタイルを並べた 1 枚の画像。"""
    if not cands:
        return None
    orig = np.asarray(Image.open(image_path).convert("RGB"))
    H, W = orig.shape[:2]
    by_id = {s["id"]: s for s in doc["strokes"]}
    tw = crop * zoom
    tiles = []
    for c in cands:
        cx, cy = c["at"]
        x0 = int(np.clip(cx - crop / 2, 0, W - crop)); y0 = int(np.clip(cy - crop / 2, 0, H - crop))
        base = cv2.resize(orig[y0:y0 + crop, x0:x0 + crop], (tw, tw), interpolation=cv2.INTER_CUBIC)
        ov = (base.astype(np.float32) * 0.55 + 255 * 0.45).astype(np.uint8)
        for (sid, _), col in ((c["a"], (230, 30, 30)), (c["b"], (30, 80, 240))):
            arr = dense_of(by_id[sid])
            pts = np.round((arr[:, :2] - (x0, y0) + 0.5) * zoom).astype(np.int32)
            cv2.polylines(ov, [pts], False, col, 2, cv2.LINE_AA)
        tile = np.hstack([base, np.full((tw, 2, 3), 255, np.uint8), ov])
        cv2.rectangle(tile, (0, 0), (46, 18), (255, 255, 255), -1)
        cv2.putText(tile, "M%d" % c["mid"], (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        tiles.append(cv2.copyMakeBorder(tile, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(120, 120, 120)))
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 255))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    Image.fromarray(np.vstack(rows)).save(out_path)
    return out_path


def apply_merges(doc, cands, mids):
    """選ばれた候補を統合する。戻り値: (採用した mid のリスト, 却下した [mid, 理由] のリスト)"""
    by_mid = {c["mid"]: c for c in cands}
    strokes = {s["id"]: s for s in doc["strokes"]}
    # 元の (stroke id, 端) が今どのストロークのどの端かを追う。統合で消えた端は None
    where = {}
    for c in cands:
        for k in (tuple(c["a"]), tuple(c["b"])):
            where[k] = k

    done, failed = [], []
    for mid in mids:
        c = by_mid.get(mid)
        if c is None:
            failed.append([mid, "unknown id"])
            continue
        wa, wb = where[tuple(c["a"])], where[tuple(c["b"])]
        if wa is None or wb is None or wa[0] == wb[0]:
            failed.append([mid, "end already used by another merge"])
            continue
        (sa, ea), (sb, eb) = wa, wb
        edge = "beta_edge" in (strokes[sa]["tag"], strokes[sb]["tag"])
        new, why = longfit.join_strokes(strokes[sa], strokes[sb], ea, eb, catmull_rom_pts, fit_catmull_rom,
                                        loose=True, fill_valley=not edge)
        if new is None:
            failed.append([mid, why])
            continue
        new.update({"id": sa, "merged_by": "vlm", "merge_id": mid, "joint": c["at"]})
        strokes[sa] = new
        del strokes[sb]
        remap = {(sa, ea): None, (sb, eb): None, (sa, 1 - ea): (sa, 0), (sb, 1 - eb): (sa, 1)}
        for k, v in where.items():
            if v in remap:
                where[k] = remap[v]
        done.append(mid)
    doc["strokes"] = [strokes[k] for k in sorted(strokes)]
    return done, failed


def make_check(image_path, out, crop=110, zoom=2, cols=4):
    """確認用（人向け）: 統合された線を [元絵 | 清書＋統合後の中心線（赤）と制御点（青）] で並べる。"""
    from render_v3 import render
    doc = json.loads((out / "strokes_final.json").read_text(encoding="utf-8"))
    merged = [s for s in doc["strokes"] if s.get("merged_by") == "vlm"]
    if not merged:
        return None
    orig = np.asarray(Image.open(image_path).convert("RGB"))
    H, W = orig.shape[:2]
    ren = cv2.cvtColor(render(doc), cv2.COLOR_GRAY2RGB)
    tw, tiles = crop * zoom, []
    for s in merged:
        cx, cy = s["joint"]
        x0 = int(np.clip(cx - crop / 2, 0, W - crop)); y0 = int(np.clip(cy - crop / 2, 0, H - crop))
        base = cv2.resize(orig[y0:y0 + crop, x0:x0 + crop], (tw, tw), interpolation=cv2.INTER_CUBIC)
        r = cv2.resize(ren[y0:y0 + crop, x0:x0 + crop], (tw, tw), interpolation=cv2.INTER_CUBIC)
        pts = np.round((dense_of(s)[:, :2] - (x0, y0) + 0.5) * zoom).astype(np.int32)
        cv2.polylines(r, [pts], False, (230, 30, 30), 1, cv2.LINE_AA)
        for q in s["points"]:
            cv2.circle(r, (int(round((q["x"] - x0 + 0.5) * zoom)), int(round((q["y"] - y0 + 0.5) * zoom))), 3, (30, 80, 240), -1, cv2.LINE_AA)
        tile = np.hstack([base, np.full((tw, 2, 3), 255, np.uint8), r])
        cv2.rectangle(tile, (0, 0), (46, 18), (255, 255, 255), -1)
        cv2.putText(tile, "M%d" % s["merge_id"], (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        tiles.append(cv2.copyMakeBorder(tile, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(120, 120, 120)))
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 255))
    Image.fromarray(np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])).save(out / "merge_check.png")
    return out / "merge_check.png"


def main():
    if "--check" in sys.argv:
        args = [a for a in sys.argv[1:] if a != "--check"]
        print("check:", make_check(args[0], Path(args[1])))
        return
    image, out = sys.argv[1], Path(sys.argv[2])
    doc = json.loads((out / "strokes.json").read_text(encoding="utf-8"))
    cj = out / "candidates.json"
    textures = json.loads(cj.read_text(encoding="utf-8")).get("textures", []) if cj.exists() else []
    cands = find_candidates(doc, skip={i for g in textures for i in g["stroke_ids"]})
    (out / "merge_cands.json").write_text(json.dumps(cands, ensure_ascii=False), encoding="utf-8")
    p = make_atlas(image, doc, cands, out / "merge_atlas.png")
    print(f"merge candidates: {len(cands)}  atlas: {p}")


if __name__ == "__main__":
    main()
