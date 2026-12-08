#!/usr/bin/env python3
"""v3 バッチ: フォルダ内の全画像を決定的トレースし、自動指標の一覧を出す（VLM 不使用）。

Usage: python run_batch.py <input_dir> <out_root> [--sheet] [--profile recall|clean] [--jobs N] [--glob "*.png"]
--profile は細線の拾い方（trace_v3.py と同じ。既定は recall）。
--jobs は並列に動かすプロセスの数（既定 1）。画像ごとに独立なので、結果は並列でも変わらない。
--glob は入力にするファイル名の型（既定 *.png）。入力フォルダに一覧画像などが混ざっているときに絞る。
出力: out_root/<name>/{strokes.json, strokes.clip, tone.png, beta.png, candidates.json, layers.png, out_*.png[, judge_sheet.png, merge_atlas.png, merge_cands.json]}
      （tone.png と beta.png は塗りの層。.clip の書き出しが一緒に作る。paint.py）
      out_root/summary.csv（本数・点数・再現率/適合率・線幅振動の警告数・処理秒）
      out_root/errors.json（途中で失敗した画像があるときだけ。ほかの画像は最後まで処理する）
指標が悪い画像（recall<97% など）だけを judge / 人手に回す、というゲートに使う。
"""
import argparse
import csv
import json
import subprocess
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from layers import PROFILES, layer_preview  # noqa: E402
from render_v3 import render  # noqa: E402
from trace_v3 import candidates, trace  # noqa: E402
from stroke_metrics import edge_metrics, metrics  # noqa: E402
import export_clip  # noqa: E402


def osc_count(doc):
    n = 0
    for s in doc["strokes"]:
        rs = [p["r"] for p in s["points"]]
        sg = [1 if b > a else -1 for a, b in zip(rs, rs[1:]) if abs(b - a) > 0.05]
        if s.get("len", 0) > 80 and sum(1 for a, b in zip(sg, sg[1:]) if a != b) >= 5:
            n += 1
    return n


def process(job):
    """1 枚をトレースして、summary.csv の 1 行を返す。失敗したら {"name", "error"} を返す（一括処理は止めない）"""
    img, root, sheet, profile = job
    name = img.stem.split("_0000")[0]
    try:
        out = root / name
        out.mkdir(parents=True, exist_ok=True)
        gray = np.asarray(Image.open(img).convert("L"))
        t0 = time.time()
        doc, Lr = trace(gray, verbose=False, profile=profile)
        cands = candidates(doc, Lr)
        dt = time.time() - t0
        doc["image"].update({"filename": img.name, "source": str(img.resolve())})
        (out / "strokes.json").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
        export_clip.export(doc, out / "strokes.clip", img)
        (out / "candidates.json").write_text(json.dumps(cands, ensure_ascii=False), encoding="utf-8")
        Image.fromarray(layer_preview(Lr)).save(out / "layers.png")
        ren = render(doc)
        Image.fromarray(np.hstack([gray, ren])).save(out / "out_compare.png")
        m, ink = ren < 128, Lr["ink"]
        k = np.ones((3, 3), np.uint8)
        rec = (ink & (cv2.dilate(m.astype(np.uint8), k) > 0)).sum() / max(ink.sum(), 1)
        prec = (m & (cv2.dilate(ink.astype(np.uint8), k) > 0)).sum() / max(m.sum(), 1)
        st = doc["stats"]
        short = sum(1 for s in doc["strokes"] if s.get("len", 99) < 5)
        row = {"name": name, "width": gray.shape[1], "height": gray.shape[0],
               "lines": st["line_strokes"], "betas": st["beta_contours"], "points": st["exported_points"],
               "pts_per_stroke": round(st["exported_points"] / max(st["stroke_count"], 1), 1),
               "short_lt5px_pct": round(100 * short / max(st["stroke_count"], 1), 1),
               "recall": round(rec * 100, 1), "precision": round(prec * 100, 1),
               "osc_warn": osc_count(doc), "tone_cands": len(cands["tone_edges"]),
               "texture_groups": len(cands["textures"]), "texture_strokes": sum(g["count"] for g in cands["textures"]),
               "tone_pct": round(100 * Lr["tone"].mean(), 1), "sec": round(dt, 1)}
        row.update(metrics(doc))
        row.update(edge_metrics(doc))
        row = {k: (float(v) if isinstance(v, np.floating) else v) for k, v in row.items()}
        if sheet:
            for tool in ("judge_sheet.py", "merge_cands.py"):
                r = subprocess.run([sys.executable, str(Path(__file__).parent / tool), str(img), str(out)],
                                   capture_output=True, text=True, encoding="utf-8", errors="replace")
                if r.returncode != 0:
                    raise RuntimeError(f"{tool} failed: {(r.stderr or r.stdout).strip()[-800:]}")
        return row
    except Exception:
        return {"name": name, "error": traceback.format_exc()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input_dir")
    ap.add_argument("out_root")
    ap.add_argument("--sheet", action="store_true")
    ap.add_argument("--profile", choices=list(PROFILES), default="recall")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--glob", default="*.png")
    args = ap.parse_args()
    src, root = Path(args.input_dir), Path(args.out_root)
    root.mkdir(parents=True, exist_ok=True)
    jobs = [(img, root, args.sheet, args.profile) for img in sorted(src.glob(args.glob))]
    names = [j[0].stem.split("_0000")[0] for j in jobs]
    if len(set(names)) != len(names):
        sys.exit("出力フォルダの名前が重なる入力がある: " + ", ".join(sorted({n for n in names if names.count(n) > 1})[:10]))
    rows, errors = [], []
    t0 = time.time()
    with Pool(max(1, args.jobs)) as pool:
        for row in pool.imap_unordered(process, jobs) if args.jobs > 1 else map(process, jobs):
            (errors if "error" in row else rows).append(row)
            print(row, flush=True)
    rows.sort(key=lambda r: r["name"])
    if errors:
        (root / "errors.json").write_text(json.dumps(sorted(errors, key=lambda r: r["name"]), ensure_ascii=False, indent=1), encoding="utf-8")
    if not rows:
        sys.exit(f"1 枚も処理できなかった（入力 {len(jobs)} 枚、失敗 {len(errors)} 枚）")
    with open(root / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    a = lambda k: round(float(np.mean([r[k] for r in rows])), 2)
    print(f"\n{len(rows)} images (profile={args.profile}, {len(errors)} failed, {time.time() - t0:.0f}s wall): "
          f"mean recall={a('recall')} precision={a('precision')} sec={a('sec')} "
          f"lines={a('lines')} osc_warn={a('osc_warn')} short%={a('short_lt5px_pct')}")
    print(f"  stroke quality: Lw={a('Lw')} long_pct={a('long_pct')} cp100={a('cp100')} infl100={a('infl100')} breaks={a('breaks')}")
    print(f"  of which beta outlines: n={a('n_edges')} cp100={a('edge_cp100')} infl100={a('edge_infl100')}; overdraw details: n={a('n_detail')}")
    if errors:
        print("  failed:", ", ".join(r["name"] for r in errors), "→", root / "errors.json")


if __name__ == "__main__":
    main()
