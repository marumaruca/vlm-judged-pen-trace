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
2. 下書きベクター：元プロジェクトと異なり、下書きのベクターデータの時点でスプライン曲線として滑らかかつ少ない制御点になるように線を最適化します。
3. 出力：ベクターデータのJSON。CSPの.clip。ベタ部分のラスターレイヤーと、ベクター主線、主線の重ね書き線（インクだまりや太い線など）、ベタ輪郭の3枚のベクターレイヤーで構成されたCSPの.clipが出ます。

**前提：GPT、Claude、GeminiなどのAIエージェント用スキルです。**
お手持ちのAIエージェントで実行してください。

なるべく高性能なモデルを使用した方が結果は良くなりますが、Astra/Fableレベルは過剰かもしれません。
しかし、AIエージェントが行うのは判断のみでありトークン使用量はかなり少ないので、使用できる中で一番良いモデルを使うのが良い結果を得られます。
Claude Fable/Opus, Gemini Neonで試験をしました。

## 注意事項
**元プロジェクトと異なり、これはAIを使用しています。** ネットや著作物から広範に学習した GPT/Claude/Gemini が、その知識に基づいて絵を判断して絵を描く仕組みは本質的にStable Diffusionなどの画像生成AIと変わりません。
いわゆる無断学習をしたAIは悪であり盗用だとする立場の方は、使用しないようにしてください。
というか、面倒なので、そういう立場の人にの対応はしません。

## 導入と実行方法

1. AIエージェントににこのページを読ませて、設置と実行をしてもらってください。
2. トレースしたいマンガ風画像（線・ベタ・トーンのある PNG）を 用意し、エージェントにこのように頼む。
> pen-judge スキルで、（画像のパス）をトレースして。出力は out/job にして。

デフォルトは汚い線もかなり多めに残ります。（有る線は消せるがない線を描くのは面倒なため）
綺麗な線だけがほしい場合は 「clean オプションで」と頼んでください。

clean はトーンや汚い部分に欠落が増えまが、元絵が綺麗な線画なら clean の方がきれいに出ることが多いです。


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

1. `PY v3/trace_v3.py <input.png> -o <out>` で決定的トレーサが清書の下書き（`strokes.json` / `strokes.clip`）を作る。
2. judge シートと統合アトラスを各 1 枚作り、エージェント（VLM）がそれを見て、選択式の `ops.json` だけを書く（座標は書かない）。
3. `PY v3/apply_ops.py <out> <out>/ops.json` で ops を適用し、`strokes_final.json` / `strokes_final.clip` ができる。
4. 人が `strokes_final.clip` を CLIP STUDIO PAINT で開いて確認し、必要なら最終修正する。

複数枚をまとめて下書きまで作るなら `PY v3/run_batch.py <入力フォルダ> <出力フォルダ> --sheet`（詳細は下の「使い方」）。

### 手順 3: judge を通さず、スクリプトだけで回す場合

下書きだけなら手順 2 の 1 だけでよい（`strokes.json` / `strokes.clip` がそのまま使える）。
judge を通さない使い方では、線の拾い方を `--profile clean` にすると余分な線が出にくい（下の「細線の拾い方を選ぶ」参照）。

作りたいデータ（設計方針）:

1. 1 本の中心線で表せる所は、なるべく 1 本で。表せない形はベタ領域や追加のストロークで補う。無理に中心線にして形が崩れるより、ベタにするほうが良い。
2. 画素の一致は目的ではない（古典的な画像処理で既に出来る）。人が 1 本と読む線が、長く滑らかな 1 本のストロークになっていることが目的。
3. 長く滑らかなスプラインを先に合わせ、それで表せない細かな形だけを小さなストロークにする。
4. VLM は座標を書かない。ベクターの座標を足掛かりにして、意味の判断だけをする。

## 仕組み

```
input.png
  │ trace_v3.py     決定的トレーサ（VLM なし）: レイヤ分離 → 線とベタ輪郭の骨格 → 長い線の当てはめ → ベタの塗り → 重ね書き
  ▼
strokes.json ＋ strokes.clip ＋ 候補（トーン境界の線 T<n>、質感のまとまり X<n>、統合候補 M<n>）
  │ judge_sheet.py / merge_cands.py   VLM に見せる画像を各 1 枚作る
  │ [VLM judge]                       選択式の ops.json を返すだけ（.agents/skills/pen-judge）
  │ apply_ops.py                      ops を決定的に適用
  ▼
strokes_final.json ＋ strokes_final.clip（CLIP STUDIO PAINT）→ 人が確認・最終修正
```

設計の理由、実測値、限界は [docs/design.md](docs/design.md)。

## 構成

```
pen-trace/
  README.md
  requirements.txt        Python の依存（numpy / scipy / scikit-image / opencv-python-headless / pillow）
  docs/
    design.md             設計・実測・決定事項・限界
    pen-guideline.md      ペン運びの指針（判断基準の正本の配布コピー）
    schema.md             variable-radius-strokes v1 スキーマと、v3 が書く追加フィールド
  v3/
    trace_v3.py           決定的トレーサ本体
    layers.py             レイヤ分離（線／ベタ／トーン／白）
    longfit.py            長い線の当てはめ（統合・制御点の最小二乗・冗長な短片の除去）、描画（被覆率）、重ね書きの小ストローク
    betafit.py            ベタを「輪郭の帯（線と一緒に細線化する）」と「内側の塗り」に分ける
    judge_sheet.py        judge 用シート（元絵｜清書、8×8 グリッド、T<n>／B<id>）
    merge_cands.py        統合候補の抽出、アトラス画像、統合の実行、確認画像
    apply_ops.py          ops.json の適用 → strokes_final.json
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
  out/batch50_recall/     batch50 の現在の出力。既定の版（--profile recall）。画像ごとのフォルダ＋summary.csv（ローカル専用、リポジトリには含まない）
  out/batch50_clean/      同じ 50 枚を --profile clean でトレースした出力
  out/batch500_clean/     batch500（2026-12-05 の 500 枚。512×512〜1536×2048）を --profile clean でトレースした出力
  out/batch50/            profile を入れる前（2026-12-03 夜の版）の出力。参照用に残してある。作ったコードは中の code_snapshot/
  .venv/                  Python 仮想環境（ローカル専用、リポジトリには含まない）
```

## 使い方

フォルダ一括（judge 用の画像も作る）:

```powershell
PY v3\run_batch.py inputs\batch50-2026-12-02 out\batch50_recall --sheet
```

枚数が多いときは `--jobs N` で並列に回す（画像ごとに独立なので結果は変わらない）。入力フォルダに一覧画像などが
混ざっているときは `--glob` で絞る。途中で失敗した画像は `errors.json` に書き出し、残りは最後まで処理する。
500 枚（clean、14 並列、judge 用の画像つき）で 32 分だった。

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
PY v3\run_batch.py inputs\batch50-2026-12-02 out\batch50_clean --sheet --profile clean
```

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

JSON から .clip だけ作り直すとき（通常はトレーサと apply_ops が自動で出す）:

```powershell
PY v3\export_clip.py out\job\strokes_final.json out\job\strokes_final.clip --image input.png
```

別の環境では `pip install -r requirements.txt` した Python で同じスクリプトを実行する。

## 出力

| ファイル | 中身 |
|---|---|
| `strokes.json` / `strokes.clip` | 決定的トレーサの出力（judge 前） |
| `strokes_final.json` / `strokes_final.clip` | judge の ops を適用した後 |

`.clip` は JSON と必ず対で出る。レイヤーは上から「重ね書き」（ベクター。インク溜まりを補う小ストローク）、「ベタ輪郭」（ベクター）、「線」（ベクター）、
「ベタ塗り」（ラスター、確認用）、「元絵」（ラスター）。塗りのレイヤーを非表示にすると、線だけで成り立っているかを確認できる。
ベクター線のブラシはアンチエイリアス「弱」相当で書き出す（強だと、線が指定の太さより細く薄く見える）。
CLIP STUDIO は「弱」でも線を半径で約 0.6px 細く描くので、`.clip` の半径は JSON の r に 0.6 を足してある（`docs/design.md` §3.8）。

ベタ（太い線の太い部分・影・瞳など）は「輪郭をペンで引いて中を塗る」ものとして表す。輪郭は線でもあるので、
ベタの縁の帯を線のインクに残したまま細線化し、線と同じ処理で引く（`beta_edge`）。線がベタの縁へ続く所
（髪の輪郭線が影の縁になる、など）は最初から 1 本の骨格になる。塗り（`beta_contour` / `beta_hole`）は内側を埋めるだけで、
輪郭の線の下にもぐる。線・輪郭・塗りで表せずに残る黒（交点のインク溜まりなど）は、重ね書きの小ストローク（`detail`）で補う。

## ワークフロー

- 自動トレースをベースに、**人間が最終修正する**。受け渡しは .clip（CLIP STUDIO PAINT）で、元絵とベクターを重ねて開ける状態にする。
- 人手で直しにくい誤り（物体のシルエットや塊の形そのものの変化）はトレース側で抑える（指針 §2.6）。細部の線の過不足は人手修正の範囲として許容する。
- 1 入力画像 = 1 サンプル。train/test の分割は画像／作品単位で行う。

## データセット設計の検討事項

- **多様性の軸は「絵柄」ではなく「ペンの使い方」**（要検討）:学習すべきは「描かれた構造 → ペンの判断（ペン種・線幅プロファイル・入り抜き／止め・遮蔽処理・面の作り方）」の写像。ペンの判断が変わらない絵柄違いは多様性として数えない。
  - Krea 生成は単一の「手」に寄りやすい。Manga109-s や Danbooru の線画は運筆の多様性の供給源になりうる。
  - 測り方の候補: トレース結果から運筆の記述子（線幅分布、テーパー頻度、面積あたりストローク数）を画像ごとに集計し、分布の広がりで足りているかを判断する。
- 前身の LLM フルトレース版は本リポジトリには含まれない。v3 系の正本は本リポジトリ。
