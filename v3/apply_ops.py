#!/usr/bin/env python3
"""judge の ops.json を strokes.json に適用する（決定的。VLM は座標を一切書かない）。

ops.json:
{
  "erase_cells": ["A2"],              セル内に収まるストロークを全削除（質感ノイズ・誤検出）
  "despeckle_cells": ["B3", "B4"],    セル内の短いストロークだけ削除（既定 < 16px）
  "despeckle_max_len": 16,
  "drop_textures": [1, 3],            短い線のまとまり X<n> を、トーンの質感として落とす
  "accept_tone_edges": [3, 5],        トーン境界の候補 T<n> を線として採用
  "reject_betas": [412],              ベタ B<id> を取り消す（トーンの誤判定）
  "merge": [1, 5, 11],                merge_atlas.png の候補 M<n> のうち「同じ 1 本」と判断した組。
                                      1 本の滑らかなスプラインで通せるときだけ成立し、通せなければ却下して報告する
  "milli_cells": ["A1"],              セル内の線をミリペン（一定幅・入り抜き無し）に統一
  "verdict": "ok" | "needs_human" | "reject_image",
  "notes": "..."
}
出力: outdir/strokes_final.json と、人が確認するための outdir/strokes_final.clip、塗りの層 outdir/tone_final.png・beta_final.png
      （落とした線はトーンに戻り、取り消したベタはベタの層から外れる。paint.py）
Usage: python apply_ops.py outdir ops.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

GRID = 8
COLS = "ABCDEFGH"


def main():
    out, ops_path = Path(sys.argv[1]), Path(sys.argv[2])
    doc = json.loads((out / "strokes.json").read_text(encoding="utf-8"))
    cj = json.loads((out / "candidates.json").read_text(encoding="utf-8"))
    cands = cj["tone_edges"]
    ops = json.loads(ops_path.read_text(encoding="utf-8"))
    W, H = doc["image"]["width"], doc["image"]["height"]
    cw, ch = W / GRID, H / GRID

    def cell_of(p):
        return COLS[min(GRID - 1, int(p["x"] // cw))] + str(min(GRID - 1, int(p["y"] // ch)) + 1)

    # 統合を最初に行う（統合後も他のストロークの id は変わらない）
    merged, merge_failed = [], []
    if ops.get("merge"):
        import merge_cands
        mc = json.loads((out / "merge_cands.json").read_text(encoding="utf-8"))
        merged, merge_failed = merge_cands.apply_merges(doc, mc, ops["merge"])

    drop = set(ops.get("drop_textures", []))
    texture = {sid for g in cj.get("textures", []) if g["gid"] in drop for sid in g["stroke_ids"]}
    erase = set(ops.get("erase_cells", []))
    desp = set(ops.get("despeckle_cells", []))
    milli = set(ops.get("milli_cells", []))
    max_len = ops.get("despeckle_max_len", 16)
    rej = set(ops.get("reject_betas", []))
    # ベタを取り消すときは、その塗り（穴を含む）と輪郭の線をまとめて外す
    rej_groups = {s.get("beta_group") for s in doc["strokes"] if s["id"] in rej and s["tag"] == "beta_contour"}
    kept = []
    n = {"merged": len(merged), "merge_rejected": len(merge_failed),
         "textures_dropped": 0, "erased": 0, "despeckled": 0, "betas_rejected": 0, "milli": 0, "tone_edges": 0}
    for s in doc["strokes"]:
        cells = {cell_of(p) for p in s["points"]}
        if s["tag"].startswith("beta"):
            if s["id"] in rej or (s.get("beta_group") in rej_groups and s.get("beta_group") is not None):
                n["betas_rejected"] += 1
                continue
            kept.append(s)
            continue
        if s["id"] in texture and "merged_by" not in s:
            n["textures_dropped"] += 1
            continue
        if cells <= erase:
            n["erased"] += 1
            continue
        if cells <= (desp | erase) and s.get("len", 1e9) < max_len:
            n["despeckled"] += 1
            continue
        if cells <= milli and s.get("pen") != "milli":
            g = s.get("grade", 0.9)
            for p in s["points"]:
                p["r"] = g
            s["pen"] = "milli"
            s["ends"] = ["stop" if e == "taper" else e for e in s["ends"]]
            n["milli"] += 1
        kept.append(s)
    acc = set(ops.get("accept_tone_edges", []))
    for c in cands:
        if c["cid"] in acc:
            c = dict(c)
            c.pop("cid")
            kept.append(c)
            n["tone_edges"] += 1
    for i, s in enumerate(kept):
        s["id"] = i
    doc["strokes"] = kept
    doc["stats"].update({"stroke_count": len(kept), "judge_ops": n, "judge_verdict": ops.get("verdict")})
    (out / "strokes_final.json").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    print("applied:", n, "->", len(kept), "strokes")
    import export_clip
    print("clip:", out / "strokes_final.clip", export_clip.export(doc, out / "strokes_final.clip"))
    for mid, why in merge_failed:
        print(f"  merge M{mid} rejected: {why}")


if __name__ == "__main__":
    main()
