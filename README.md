# vlm-judged-pen-trace ― 漫画風画像から清書ベクターストロークを作る


![左元画像, 右出力画像（出力をラスター化）](docs/out_compare.png)

## 概要
マンガ風絵柄の画像（線・ベタ・トーンを含む）から、ペン運びとして自然な清書ベクター（variable-radius-strokes v1）を作るスキルです。

[line-trace-strokes](https://github.com/nekomimianko/line-trace-strokes) の処理をベースに、綺麗な線を作成することを目的としています。
元プロジェクトではピクセル単位の再現を重視していましたが、本プロジェクトは比較的大胆な編集を行います。元の絵からの微小な変更は許容して、綺麗なストロークになることを重視しています。

決定的トレーサ（line-trace-strokesベースのアルゴリズム）がベクターの下書きを作り、
AIエージェントがスキル（`.agents/skills/pen-judge/`） に従い、 線の意味判断（統合の可否・トーン境界・質感のまとまりの採否）のjudgeを行います。
その判断結果をもとに、決定的アルゴリズムで清書を行います。

1. 入力：画像。マンガのようにペンで描かれたものを想定。ベタやトーンが存在することも許容。
2. 下書きベクター：ラスター画像から変換した生のベクター。（元プロジェクトと異なり）下書きのベクターデータの時点でスプライン曲線として滑らかかつ少ない制御点になるように線を最適化し、断片化されてはいるものの滑らかなストロークのデータを作ります。
3. 出力：ベクターデータのJSON、塗りの画像2枚（ベタとトーン）、CSPの.clip。.clipは、ベクター主線、主線の重ね書き線（インクだまりや太い線など）、ベタ輪郭の3枚のベクターレイヤーと、ベタ塗り、トーン、元絵の3枚のラスターレイヤーで構成されます。ベタの中の白抜き（白い線やハイライト）の正確な形は、ラスターのベタ塗りレイヤーが持ちます。ベクターのベタ輪郭は滑らかなペン線なので、縁とは画素単位では一致しません。

**前提：GPT、Claude、GeminiなどのAIエージェント用スキルです。**
お手持ちのAIエージェントで実行してください。

なるべく高性能なモデルを使用した方が結果は良くなりますが、Astra/Fableレベルは過剰かもしれません。
しかし、AIエージェントが行うのは判断のみでありトークン使用量はかなり少ないので、使用できる中で一番良いモデルを使うのが良い結果を得られます。
Claude Fable/Opus, Gemini Neonで試験をしました。

## 注意事項
**元プロジェクトと異なり、これはAIを使用しています。** ネットや著作物から広範に学習した GPT/Claude/Gemini が、その知識に基づいて絵を判断して絵を描く仕組みは本質的にStable Diffusionなどの画像生成AIと変わりません。
いわゆる無断学習をしたAIは悪であり盗用だとする立場の方は、使用しないようにしてください。
というか、面倒なので、そういう立場の人への対応はしません。

## 導入と実行方法

1. AIエージェントにこのページを読ませて、設置と実行をしてもらってください。
2. トレースしたいマンガ風画像（線・ベタ・トーンのある PNG）を 用意し、エージェントにこのように頼む。
> pen-judge スキルで、（画像のパス）をトレースして。出力は out/job にして。

デフォルトは汚い線もかなり多めに残ります。（有る線は消せるがない線を描くのは面倒なため）
綺麗な線だけがほしい場合は 「clean オプションで」と頼んでください。

clean はトーンや汚い部分に欠落が増えますが、元絵が綺麗な線画なら clean の方がきれいに出ることも多いです。


----

利用者説明ここまで。
ここから下はAIに読ませる。人間は読まなくても良い。

----

### 必要なもの

スキルに必要なスクリプト等はすべてこのリポジトリに含まれています。

- **Python 3** と依存パッケージ（下の手順で `requirements.txt` を入れる）。
- **スキルを実行できる LLM / VLM エージェント**。judge の手順はスキルとして同梱されているので、エージェントにはこのリポジトリを開いた状態で使わせること。
  - Claude Code は `.claude/skills/pen-judge/` を読む（`.agents/` は読まない）。
  - agy / Codex などは `.agents/skills/pen-judge/` を読む。中身はどちらも同じ。
- 結果の確認用に **CLIP STUDIO PAINT**（`.clip` を開くため。無くても `strokes.json` はそのまま使える）。

### 手順 1: 導入

```
git clone git@github.com:nekomimianko/vlm-judged-pen-trace.git
cd vlm-judged-pen-trace
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt   # Windows の例。macOS / Linux は .venv/bin/python
```

以降のコマンド例で `PY` と書いたら、この Python のこと。

### 手順 2: 実行（エージェントに任せるのが基本形）

トレースしたいマンガ風画像（線・ベタ・トーンのある PNG）を用意し、エージェントにこう頼む。

> pen-judge スキルで、（画像のパス）をトレースして。出力は out/job にして。

エージェントがスキルの手順どおりに進める：

1. `PY v3/trace_v3.py <input.png> -o <out>` で決定的トレーサが清書の下書き（`strokes.json` / `strokes.clip`）と、塗りの層（`tone.png` / `beta.png`）を作る。
2. judge シートと統合アトラスを各 1 枚作り（`v3/judge_sheet.py`、`v3/merge_cands.py`）、エージェント（VLM）がそれを見て、選択式の `ops.json` だけを書く（座標は書かない）。
3. `PY v3/apply_ops.py <out> <out>/ops.json` で ops を適用し、`strokes_final.json` / `strokes_final.clip` と、塗りの層（`tone_final.png` / `beta_final.png`）ができる。
4. 人が `strokes_final.clip` を CLIP STUDIO PAINT で開いて確認し、必要なら最終修正する。

複数枚をまとめて下書きまで作るなら `PY v3/run_batch.py <入力フォルダ> <出力フォルダ> --sheet`（詳細は下の「使い方」）。

### 手順 3: judge を通さず、スクリプトだけで回す場合

下書きだけなら手順 2 の 1 だけでよい（`strokes.json` / `strokes.clip` / `tone.png` / `beta.png` がそのまま使える）。
judge を通さない使い方では、線の拾い方を `--profile clean` にすると余分な線が出にくい（下の「細線の拾い方を選ぶ」参照）。

作りたいデータ（設計方針）:

1. 1 本の中心線で表せる所は、なるべく 1 本で。表せない形はベタ領域や追加のストロークで補う。無理に中心線にして形が崩れるより、ベタにするほうが良い。
2. 画素の一致は目的ではない（古典的な画像処理で既に出来る）。人が 1 本と読む線が、長く滑らかな 1 本のストロークになっていることが目的。
3. 長く滑らかなスプラインを先に合わせ、それで表せない細かな形だけを小さなストロークにする。
4. VLM は座標を書かない。ベクターの座標を足掛かりにして、意味の判断だけをする。

## 仕組み

```
input.png
  │ trace_v3.py     決定的トレーサ（VLM なし）: 地の濃さをそろえる → レイヤ分離（線／ベタ／トーン） → 線とベタ輪郭の骨格
  │                 → ベタの塗り（インクの縁に置く） → 長い線の当てはめ → 重ね書き
  │ paint.py        塗りの層（.clip の書き出しが呼ぶ）: 入力から、描いた線とベタを取り除いてトーンに、ベタの範囲の黒をベタにする
  ▼
strokes.json ＋ tone.png ＋ beta.png ＋ strokes.clip ＋ candidates.json（トーン境界の線 T<n>、質感のまとまり X<n>）
  │ judge_sheet.py                    judge シート（judge_sheet.png）を作る
  │ merge_cands.py                    統合候補 M<n> を選び、統合アトラス（merge_atlas.png）を作る
  │ [VLM judge]                       2 枚を見て、選択式の ops.json を返すだけ（.agents/skills/pen-judge）
  │ apply_ops.py                      ops を決定的に適用
  ▼
strokes_final.json ＋ tone_final.png ＋ beta_final.png ＋ strokes_final.clip（CLIP STUDIO PAINT）→ 人が確認・最終修正
```

設計の理由、実測値、限界は [docs/design.md](docs/design.md)。

## 構成

```
vlm-judged-pen-trace/
  README.md
  LICENSE                 MIT License
  requirements.txt        Python の依存（numpy / scipy / scikit-image / opencv-python-headless / pillow）
  docs/
    design.md             設計・実測・決定事項・限界
    pen-guideline.md      ペン運びの指針（判断基準の正本の配布コピー）
    schema.md             variable-radius-strokes v1 スキーマと、v3 が書く追加フィールド
    out_compare.png       この README の冒頭の画像
  v3/
    trace_v3.py           決定的トレーサ本体
    layers.py             レイヤ分離（線／ベタ／トーン／白）。はじめに、なめらかな灰色の地を紙の白までそろえる。細線の拾い方（PROFILES）もここ
    betafit.py            ベタを「輪郭の帯（線と一緒に細線化する）」と「内側の塗り（インクの縁に置く閉ストローク）」に分ける
    longfit.py            長い線の当てはめ（統合・制御点の最小二乗・冗長な短片の除去）、描画（被覆率）、重ね書きの小ストローク
    paint.py              塗りの層（tone.png / beta.png）。入力とストロークから作る。単独でも使える
    judge_sheet.py        judge 用シート（元絵｜清書、8×8 グリッド、T<n>／B<id>／X<n>）
    merge_cands.py        統合候補の抽出、アトラス画像、統合の実行、確認画像
    apply_ops.py          ops.json の適用 → strokes_final.json / strokes_final.clip / tone_final.png / beta_final.png
    run_batch.py          フォルダ一括トレース＋指標の一覧（summary.csv）
    stroke_metrics.py     ストローク品質の指標（breaks / cp100 / infl100 / Lw / long_pct）
    render_v3.py          レンダラ（CLIP STUDIO のベクター線と同じ補間＋ベタ fill）と再現率・適合率
    views_v3.py           拡大ビュー（元絵｜清書｜ストローク別の色分けと制御点）
    validate_strokes.py   スキーマ検証＋線幅振動の警告
    export_clip.py        .clip 書き出し（トレーサと apply_ops が毎回呼ぶ。単独でも使える）
  .agents/skills/pen-judge/   判定役のスキル（.claude/skills/pen-judge/ は同じ内容のコピー）
  vendor/clipvec/         .clip 読み書きライブラリ（https://github.com/nekomimianko/clipvec, MIT）
  gen/                    入力画像の生成スクリプト（ComfyUI 向け。出力先は環境変数 GEN_OUTDIR、既定は inputs/ 配下）
  inputs/                 入力画像（pilot 8 枚、batch50 50 枚、batch500 500 枚。ローカル専用、リポジトリには含まない）
  out/                    出力（ローカル専用、リポジトリには含まない）。下の表
  .venv/                  Python 仮想環境（ローカル専用、リポジトリには含まない）
```

`out/` にある出力と、それを作った版（開発機の手元にあるもの。どれも画像ごとのフォルダ＋`summary.csv`）:

| フォルダ | 中身 |
|---|---|
| `out/batch50_recall_v315/` | batch50 の現在の出力（2026-12-08 夜の版。`docs/design.md` §3.15）。既定の版（`--profile recall`） |
| `out/batch50_clean_v315/` | 同じ 50 枚を `--profile clean` でトレースした出力（同じ版） |
| `out/batch50_recall/`、`out/batch50_clean/` | ひとつ前の版（§3.14）の出力。見比べ用に残してある |
| `out/batch500_clean/` | batch500（2026-12-05 の 500 枚。512×512〜1536×2048）を `--profile clean` でトレースした出力。2026-12-05 の版（§3.13 より前）のもので、今の版では作り直していない（`tone.png` / `beta.png` も無い） |
| `out/batch50/` | profile を入れる前（2026-12-03 夜の版）の出力。参照用に残してある。作ったコードは中の `code_snapshot/` |

## 使い方

フォルダ一括（judge 用の画像も作る）:

```powershell
PY v3\run_batch.py inputs\batch50-2026-12-02 out\batch50_recall_v315 --sheet --jobs 6
```

出力フォルダには、画像ごとのフォルダ（名前は入力のファイル名から。`b01` など）と、指標の一覧 `summary.csv` ができる。
同じ出力フォルダを指定すると上書きするので、前の出力を残したいときはフォルダ名を変える。
`--sheet` を付けないと、judge 用の画像（`judge_sheet.png` / `merge_atlas.png` / `merge_cands.json`）は作らない。

枚数が多いときは `--jobs N` で並列に回す（画像ごとに独立なので結果は変わらない）。入力フォルダに一覧画像などが
混ざっているときは `--glob` で絞る。途中で失敗した画像は `errors.json` に書き出し、残りは最後まで処理する。
今の版の処理時間は、batch50（1024×1024 前後）を 6 並列で回して、1 枚あたり recall が 43.5 秒、clean が 28.2 秒
（`summary.csv` の `sec` の平均。トレースだけの時間で、`.clip` の書き出しと judge 用の画像に、別に数秒かかる）。
下は batch500 を作ったときのコマンド（2026-12-05 の版で、14 並列・judge 用の画像つきで 32 分だった。今の版では測り直していない）。

```powershell
PY v3\run_batch.py inputs\batch500-2026-12-05 out\batch500_clean --sheet --profile clean --jobs 14 --glob "m*.png"
```

### 細線の拾い方を選ぶ（`--profile`）

`trace_v3.py` と `run_batch.py` は `--profile recall`（既定）か `--profile clean` を取る。違いは、インクのしきい値に届かない
細い線の拾い方だけ（`v3/layers.py` の `PROFILES`）。どちらでトレースしたかは `strokes.json` の `stats.profile` に残る。

| | `recall`（既定） | `clean` |
|---|---|---|
| 拾う線 | 地を問わず、線状の暗い筋をすべて | 黒に近く、片側が紙の白になっている線だけ |
| 得意 | トーンの上の線、影の中の線、淡い線が漏れない | 余分な線がほぼ出ない。judge を通さなくても線画として読める |
| 苦手 | 網点・砂目・織り目の粒の並びも短い線になる（多い絵で数百〜2 千本） | トーンの上と影の中の線が漏れる |
| judge | 質感のまとまり `X<n>` を落とす判定が要る（50 枚中 38 枚） | `X<n>` は出ない |

使い分けの目安: 線を落としたくないとき、judge を通すときは `recall`。judge を通さずに使うとき、トーンの多い絵で
短い線が邪魔なときは `clean`。数字の比較は `docs/design.md` §3.12。

```powershell
PY v3\run_batch.py inputs\batch50-2026-12-02 out\batch50_clean_v315 --sheet --profile clean --jobs 6
```

batch50 の平均（judge 前。2026-12-08 夜の版）:

| | 線の本数 | breaks | cp100 | infl100 | Lw | long_pct | 再現率 / 適合率 |
|---|---|---|---|---|---|---|---|
| `recall` | 1027 | 34.8 | 12.18 | 1.01 | 183 | 54.8 | 99.60 / 99.86 |
| `clean` | 469 | 19.5 | 9.93 | 1.14 | 222 | 65.6 | 99.61 / 99.88 |

指標の意味は `docs/design.md` §1。recall の本数と breaks には、judge が落とす前の質感の短い線が入っている。

1 枚ずつ:

```powershell
PY v3\trace_v3.py input.png -o out\job
```
```powershell
PY v3\trace_v3.py input.png -o out\job_clean --profile clean
```
```powershell
PY v3\judge_sheet.py input.png out\job
```
```powershell
PY v3\merge_cands.py input.png out\job
```

VLM（または人）が `out\job\judge_sheet.png` と `out\job\merge_atlas.png` を見て `out\job\ops.json` を書く
（形式と判断基準は `.agents/skills/pen-judge/SKILL.md`）。そのあと:

```powershell
PY v3\apply_ops.py out\job out\job\ops.json
```
```powershell
PY v3\validate_strokes.py out\job\strokes_final.json
```

確認用:

```powershell
PY v3\merge_cands.py input.png out\job --check
```
```powershell
PY v3\views_v3.py input.png out\job\strokes_final.json -o out\job\zoom.png --box 270,320,590,500 --zoom 3
```

JSON から .clip だけ作り直すとき（通常はトレーサと apply_ops が自動で出す。`.clip` と同じ場所に、塗りの層の画像も一緒に書く。
`strokes_final.clip` なら `tone_final.png` / `beta_final.png`）:

```powershell
PY v3\export_clip.py out\job\strokes_final.json out\job\strokes_final.clip --image input.png
```

別の環境では `pip install -r requirements.txt` した Python で同じスクリプトを実行する。

## 出力

| ファイル | 中身 |
|---|---|
| `strokes.json` / `strokes.clip` | 決定的トレーサの出力（judge 前）。JSON の形式は `docs/schema.md` |
| `tone.png` / `beta.png` | 塗りの層（judge 前のストロークに対応）。下の説明 |
| `candidates.json` | judge に出す候補（トーン境界の線 `T<n>`、質感のまとまり `X<n>`）。`judge_sheet.py` と `apply_ops.py` が読む |
| `layers.png` | レイヤ分離の確認画像（線／ベタ／トーンの色分け） |
| `judge_sheet.png` | judge シート（`judge_sheet.py`） |
| `merge_atlas.png` / `merge_cands.json` | 統合アトラスと、統合候補 `M<n>`（`merge_cands.py`） |
| `ops.json` | judge（VLM または人）が書く判断 |
| `strokes_final.json` / `strokes_final.clip` | judge の ops を適用した後（`apply_ops.py`） |
| `tone_final.png` / `beta_final.png` | 塗りの層（judge 後のストロークに対応） |
| `merge_check.png` | 統合した箇所の確認画像（`merge_cands.py --check`） |
| `out_compare.png` | 元絵｜ストロークを描いた画像（`run_batch.py` だけが出す） |
| `summary.csv` / `errors.json` | 出力フォルダの直下。画像ごとの指標の一覧／失敗した画像の一覧（`run_batch.py` だけが出す。`errors.json` は失敗があるときだけ） |

JSON のストロークは `tag` で種類が分かれる: `line`（線）、`beta_edge`（ベタの輪郭の線）、`detail`（重ね書きの小ストローク）、
`tone_edge`（トーン境界の線）、`beta_contour` / `beta_hole`（ベタの塗りと、その中の白抜き。`fill` 付きの閉ストローク）。
`.clip` のベクターレイヤーに入るのは線だけで、塗りの閉ストロークは JSON にだけある（`.clip` ではラスターの「ベタ塗り」が形を持つ）。

後段では線と塗りを別々に使うので、1 枚の入力から「線（ストローク）」「ベタ」「トーン」の 3 つがそろう:

- `tone.png` ― トーン（グレースケール、白地）。入力から、描いた線とベタを取り除いた残り。線とベタがあった所は、まわりの地の濃さで
  埋めてある（線の縁の中間調も取り除く）。ストロークにならなかったもの（淡すぎる線、トーンの粒、濃淡のむら）は、ここに残る。
  judge で落としたストロークは、`tone_final.png` ではトーンに戻る。広いベタの下は、まわりのトーンを滑らかに繋いだ推定。
- `beta.png` ― ベタ（グレースケール、白地に黒）。ベタの範囲で、入力の黒がどれだけ乗っているか。縁の中間調も、ベタの中の白い線や
  ハイライトも、入力の画素のまま。JSON の塗り（`beta_contour` / `beta_hole`）は、インクの縁（黒と白の中間）に置いた多角形で、
  ベタの形（外周と、中の白抜き）を持つ。縁の中間調や、淡い灰色の筋まで要るときは `beta.png` を使う。
- 重ね方は `入力 ≒ トーン × ベタ × (1 − 線)`（どれも白を 1 とする）。

塗りの層だけを作り直すとき（ストロークを手で直した後など）:

```powershell
PY v3\paint.py input.png out\job\strokes_final.json
```

`.clip` は JSON と必ず対で出る。レイヤーは上から「重ね書き」（ベクター。インク溜まりを補う小ストローク）、「ベタ輪郭」（ベクター）、「線」（ベクター）、
「ベタ塗り」（ラスター。`beta.png` と同じ）、「トーン」（ラスター。`tone.png` と同じ）、「元絵」（ラスター）。ベタ塗りとトーンは、黒に不透明度で
濃さを持たせてあり、紙の白は透明。塗りのレイヤーを非表示にすると、線だけで成り立っているかを確認できる。
ベクター線のブラシはアンチエイリアス「弱」相当で書き出す（強だと、線が指定の太さより細く薄く見える）。
CLIP STUDIO は「弱」でも線を半径で約 0.6px 細く描くので、`.clip` の半径は JSON の r に 0.6 を足してある（`docs/design.md` §3.8）。

ベタ（太い線の太い部分・影・瞳など）は「輪郭をペンで引いて中を塗る」ものとして表す。輪郭は線でもあるので、
ベタの縁の帯を線のインクに残したまま細線化し、線と同じ処理で引く（`beta_edge`）。線がベタの縁へ続く所
（髪の輪郭線が影の縁になる、など）は最初から 1 本の骨格になる。塗り（`beta_contour` / `beta_hole`）はインクの縁に置き、
ベタの形を決める。輪郭の線は塗りの中に収まる。髪や服のように太い黒い面（半径 11px の円が入る所）は、太い線にせず、必ずベタにする。
線・輪郭・塗りで表せずに残る黒（交点のインク溜まりなど）は、重ね書きの小ストローク（`detail`）で補う。

ベタの縁と、ベタの中の白（白い線、ハイライト）がどこまで正確か（batch50 での実測。`docs/design.md` §3.15）:

| 表し方 | 入力の縁（濃さ 128 の等高線）からのずれ | 向いている用途 |
|---|---|---|
| `beta.png`（`.clip` の「ベタ塗り」） | 入力の画素のまま | 形を正確に使いたいとき。淡い灰色の細い筋も残る |
| 塗りの閉ストローク（`beta_contour` / `beta_hole`） | 中央値 0.17px（0.5px を超える所は 26.5%。うち 17% は、黒がベタにならず線で描かれていて、塗りが無い所） | ベクターで形が要るとき。当てはめの許容は 0.25px で、細い形は幅の 4 分の 1 まで狭める。面積 1px² 以上の白抜きを持つ |
| 輪郭の線（`beta_edge`。`.clip` の「ベタ輪郭」） | 中央値 0.43px（1px を超える所は 24.7%） | ペンで引く輪郭として。縁の帯の中心を通る滑らかな線で、縁をなぞってはいない |

- 輪郭の線を縁に合わせ込むと、うねりと制御点が倍以上に増えて線として使えなくなるので、合わせていない（§3.15 の「やめたこと」）。
  `.clip` で白抜きの形を確かめるときは「ベタ塗り」を表示し、ベクターだけで見るときは、輪郭の線が白抜きの縁を画素単位ではなぞらない前提で見る。
- 幅 1〜2px の淡い灰色の筋（はっきり白くない白抜き）は、塗りの閉ストロークでは細るか消える。`beta.png` には残る。
- ここの数字は自前の描画で測ったもので、CLIP STUDIO の画面では測っていない。

## ワークフロー

- 自動トレースをベースに、**人間が最終修正する**。受け渡しは .clip（CLIP STUDIO PAINT）で、元絵とベクターを重ねて開ける状態にする。
- 人手で直しにくい誤り（物体のシルエットや塊の形そのものの変化）はトレース側で抑える（指針 §2.6）。細部の線の過不足は人手修正の範囲として許容する。
- 1 入力画像 = 1 サンプル。train/test の分割は画像／作品単位で行う。


## ライセンス

MIT License（`LICENSE` ファイル参照）。同梱の `vendor/clipvec/` も MIT ライセンスです。
