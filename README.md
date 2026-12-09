# ai4i-pdm-training-pipeline

UCI公開の予知保全データ（AI4I 2020 Predictive Maintenance Dataset）を使い、「データ検証（異常データでの停止）→ 学習 → 評価と合格判定ゲート」の3工程を Python と Kubeflow Pipelines v2（KFP v2）で組んだ検証用リポジトリ。

## 動作デモ（約60〜75秒）

<!-- ブロック4で、リポジトリをPublicにしたあとGitHubのWeb編集画面へMP4をドラッグ＆ドロップし、出てきたURLをこの行に単独で貼る -->

動画で確認できる内容：
- `ruff check .` と `pytest -v`（全25本）の実行結果
- 正常データでの KFP v2 ローカル実行（PASS）
- 欠損値と負の回転数を混ぜた異常データでの緊急停止（工程1で ValueError を出して後続を止める）
- 基準を意図的に 0.99 まで上げたときの不合格判定（FAIL と未達理由2件の出力）

---

## 1. 作った目的とデータの選定理由

### 目的
これまで学習してきた MLOps パイプライン（データ検証・学習・評価ゲート）の知識を座学で終わらせず、開発環境づくりから自動テスト、パイプライン定義、ローカルでの動作確認までを一通り自分の手で動かして確かめるために作成した。

実務の機械学習パイプラインで問題になりやすい次の4点を、最小構成で実際に防げる形に落とし込んでいる。
- 別の環境でも同じライブラリ・同じ結果で動く再現性
- 欠損や異常値を含むデータが来たときに学習へ流さず止める仕組み
- 答えのカンニング（データリーク）が学習に混ざらない二重チェック
- 故障が少ない偏ったデータでも正解率（Accuracy）に騙されない評価基準と合否ゲート

あわせて、IT開発実務未経験の自分がゼロから実装と検証を進めたときに「具体的にどこで詰まり、何に時間を取られ、どう直したか」を一次ログ（`docs/dev_log.md`）として残している。

### データに AI4I 2020 を選んだ理由
高専で機械・知能ロボット系を学んでいたため、フライス盤の運転記録（温度、回転数、トルク、工具摩耗時間など）の項目は半分ほどが既知の単語だった。データ項目の意味を調べることに時間を取られすぎず、本来の目的であるパイプライン実装・異常時停止のテスト・検証作業に集中できると判断して選んだ。

### データの出典とライセンス（CC BY 4.0）
リポジトリ内の `data/ai4i2020.csv` は、以下の公開データを改変せずそのまま同梱している。
- データセット名：AI4I 2020 Predictive Maintenance Dataset
- 著者：Stephan Matzka (2020)
- 出典：UCI Machine Learning Repository (https://doi.org/10.24432/C5HS5C)
- ライセンス：Creative Commons Attribution 4.0 International (https://creativecommons.org/licenses/by/4.0/)
- 改変の有無：同梱している生CSVは未改変（不要列の除外はパイプライン実行時の処理内で行う）

---

## 2. 構成と使っているツール

### パイプラインの全体図
`kfp visualize` で `pipelines/compiled_pipeline.yaml` から出力した構成図（元ファイル：`docs/pipeline_dag.md`）。

```mermaid
flowchart TD
  n2["validate-data-op（工程1: データ検証・異常時停止・リーク列除外）"]
  n1["train-model-op（工程2: 二重リーク検査・層化分割・学習）"]
  n0["evaluate-and-gate-op（工程3: PR-AUC / Recall計測・合否判定）"]
  n2 --> n1
  n1 --> n0
```

### 普通のPython版とKFP版の使い分け（現状の前提）
- 普通のPython版（`src/pdm_mlops_pipeline/` と `scripts/run_local_python.py`）：各工程の処理確認と `pytest` による自動テスト用。
- KFP v2 版（`pipelines/kfp_pipeline.py`）：クラウド基盤にも持ち込める設計図ファイル（`pipelines/compiled_pipeline.yaml`）の生成と、工程間のデータ・モデル・スコア受け渡しの確認用。
- 現在の実行方法：WSL2（Ubuntu）上で `kfp.local.SubprocessRunner(use_venv=False)` を使ってローカル試運転している。現時点では Docker コンテナおよび Google Cloud 上での本番実行は未使用。

### 実行環境と選定理由（実測バージョン）
- Python `3.11.18` / `uv`：`uv.lock` と `.python-version` でバージョンを固定し、別環境でも `uv sync` で再現できるようにした。KFPの動作安定性を見て 3.11 系に固定。
- `ruff` `0.17.6`：文法エラーや書式崩れの自動点検用。
- `pytest` `9.2.0`：コードを変えたときに正常動作と異常停止が壊れていないか自動で点検するため。
- `kfp` `2.18.2`：ローカルで異常系まで十分に確かめてから、後からクラウドへ最小回数だけ投入できる形にしておくため。Google Cloud は2026年11月16日以降の規約変更で新規無料トライアルの $300 クレジットが旧 Vertex AI 系の対象外となる条件があるため、先にローカルで固める手順を選んだ。
- `pandas` `3.1.1` / `scikit-learn` `1.9.1`：追加のビルドトラブルを避け、まずは標準的な `RandomForestClassifier` でパイプライン全体の挙動確認を優先した。

---

## 3. 生データの確認結果と3工程の仕様

### 生CSVを `scripts/inspect_data.py` で実測して見つかったズレ
UCIの説明ページをそのまま使わず、手元の `data/ai4i2020.csv`（10,000行・14列・欠損0件）を実測したところ、以下の違いがあった。
- 説明ページには 1列目が `UID` と書かれていたが、実際のCSVは `UDI` だった。
- `Type` の割合は説明ページだと L 50% / M 30% / H 20% だが、実測は L 6,000件（60%） / M 2,997件（30%） / H 1,003件（10%）だった。
- 故障モード5列（`TWF`, `HDF`, `PWF`, `OSF`, `RNF`）のどれかが 1 かどうかと `Machine failure` が一致しない行が 27件 あった。
- `Machine failure` の内訳は 0（正常）が 9,661件（96.61%）、1（故障）が 339件（3.39%）で偏りが大きかった。

### 使う列と除外する列（データリーク対策）
- 学習に使う特徴量（6列）：`Type`, `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`
- 正解ラベル（1列）：`Machine failure`（0: 正常 / 1: 故障）
- 学習前に落とす列（7列）：
  - `UDI`, `Product ID`：識別番号のため除外。
  - `TWF`, `HDF`, `PWF`, `OSF`, `RNF`：故障後にわかる原因フラグであり、入力に残すとデータリーク（答えのカンニング）になるため除外。工程1で列を落とし、工程2の学習直前にもこれら5列が入っていないか再度チェックしている。

### 工程1：データ検証（異常があれば ValueError で止める）
以下の6項目を検査し、1つでも違反があれば後続の学習へ流さず停止する。複数の違反があるときは1個目で止めず、全理由をまとめて表示する（定数は `src/pdm_mlops_pipeline/config.py` に集約）。
1. 必須7列（特徴量6列 + `Machine failure`）がすべて揃っていること
2. 行数が 100行 以上あること（引数で変更可）
3. 必須7列に欠損値（NaN）が 1マス もないこと
4. `Type` が文字列型で、値が `L` / `M` / `H` のみであること
5. 数値5列が数値型で、以下の物理的許容範囲内に収まっていること
   - `Air temperature [K]`：200.0 〜 400.0
   - `Process temperature [K]`：200.0 〜 450.0
   - `Rotational speed [rpm]`：1.0 〜 10000.0
   - `Torque [Nm]`：0.0 〜 500.0
   - `Tool wear [min]`：0.0 〜 1000.0
6. `Machine failure` が数値型で、値が `0` / `1` のみであること

### 工程2・3：学習設定と合格判定ゲート
- データ分割と学習：前処理の前に層化分割（`test_size=0.2`, `stratify=y`, `random_state=42` → 訓練8,000行・テスト2,000行）を実施。`ColumnTransformer`（`Type` を One-Hot 化）と `RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42)` を `scikit-learn` の `Pipeline` にまとめて学習する。
- 評価指標の決め方：故障が 3.39% しかないため、全部「正常」と予測しても Accuracy は 96.61% になる。そのため Accuracy は参考値のみとし、偏りのあるデータ向けの PR-AUC（`average_precision_score`）と、故障の見逃しを抑えるための Recall を合格基準に使った。
- 合格判定ゲートのデフォルト基準：`PR-AUC >= 0.70` かつ `Recall >= 0.50`。
- 直線構成にした理由：KFPのローカル実行（`kfp.local`）は条件分岐構文（`dsl.If`）に対応していないため、工程1 → 2 → 3 をまっすぐつなぎ、工程3の中で `PASS` / `FAIL` と未達理由をJSONとKFP Metricsへ記録する設計にしている。

---

## 4. 実験結果とテスト内容

### KFP v2 ローカル実行の3パターン検証（WSL2 Ubuntu / Docker未使用）

| パターン | 入力・基準 | 結果 | 所要時間 | 確認できたこと |
| :--- | :--- | :--- | :--- | :--- |
| 実験A（正常＋通常基準） | `data/ai4i2020.csv` / PR-AUC>=0.70, Recall>=0.50 | PASS (`passed: true`) | — | 3工程完走。スコアと混同行列が普通のPython版と全項目一致。 |
| 実験B（壊れた異常データ） | `Air temperature [K]` に欠損1件 + `Rotational speed [rpm]` に `-100` | FAILURE（緊急停止） | 0.847秒 | 工程1が2点の異常を同時検知し `ValueError` で停止。工程2・3は未実行。 |
| 実験C（厳しい基準） | `data/ai4i2020.csv` / PR-AUC>=0.99, Recall>=0.99 | 完走・FAIL (`passed: false`) | 3.990秒 | 最後まで動いた上で、工程3がPR-AUCとRecallの未達理由2件を記録。 |

### 実験A（および普通Python版）の実測スコア（テストデータ2,000件・うち故障68件）

| 指標 | 実測値 | 備考 |
| :--- | :--- | :--- |
| PR-AUC（ゲート基準） | 0.759440 | 基準 0.70 以上で合格 |
| Recall（ゲート基準） | 0.676471 | 故障68件中 46件を検知（基準 0.50 以上で合格） |
| Precision | 0.754098 | 故障予測61件中 46件が実際の故障 |
| F1 | 0.713178 | — |
| ROC-AUC | 0.969587 | 参考値 |
| Accuracy | 0.981500 | クラス不均衡のためゲート判定には使わない |
| 混同行列 | TN=1917 / FP(誤警報)=15 / FN(見逃し)=22 / TP(検知)=46 | 誤警報15件・見逃し22件が残る |

### 自動テスト（`pytest` 全25本）
- `tests/test_validate.py`（12本）：正常通過、ID・リーク列の除去、異常時にファイルを作らず止まること、6種類の異常ルールと複数異常の同時検知
- `tests/test_train.py`（6本）：工程1を迂回してリーク列付きCSVを渡しても拒否すること、層化分割の件数、同じシードで同じ予測確率が出ること
- `tests/test_evaluate.py`（6本）：PASS / 両方未達FAIL / Recallのみ未達FAIL の分岐、モデルやテストCSVがないときの停止
- `tests/test_pipeline_compile.py`（1本）：`--mode compile` で YAML が生成され3工程の名前が含まれること

---

## 5. 品質・運用・安全・コスト面の整理（できていること／まだのこと）

実務で気にするべき「機能以外の項目（止まり方、再現性、保守性、セキュリティ、費用）」について、今回の範囲でやったことと今後の課題を分けて整理した。

| 観点 | 今回やったこと | まだできていないこと（次の課題） |
| :--- | :--- | :--- |
| 異常時の止まり方 | 欠損・型違い・範囲外・列不足を工程1で検知して緊急停止（0.847秒）。異常時は出力ファイルを作らない。 | 運用開始後にデータの傾向が変わる（データドリフト）場合の自動監視。 |
| 再現性・環境の移行 | `uv.lock` と `.python-version`（3.11）で依存を固定。シード42固定。KFP IR YAML へコンパイル済み。 | Docker コンテナ化によるOS差分の吸収（現状のローカル実行は WSL2 / Linux 前提）。 |
| 保守性・点検のしやすさ | `pytest` 25本と `ruff` で変更時の点検が可能。定数を `config.py` に集約。 | KFP軽量コンポーネントの制約上、`src/` と `pipelines/kfp_pipeline.py` で処理コードが重複している。コンテナ化で一本化予定。 |
| セキュリティ・個人情報 | `pyproject.toml` から実メールアドレスを削除し、Gitも `noreply` 設定に変更。`joblib.load` は自パイプラインで作ったファイルのみ読む前提を明記。 | クラウド実行時のサービスアカウント最小権限設定。 |
| クラウド費用の配慮 | まずローカル実行で異常系まで確認し、無駄な試行課金を避けた。 | Google Cloud の支出上限設定（Spend cap budgets）と予算アラートを入れた上での最小回数本番実行。 |
| テストの自動化 | 手元コマンドで `ruff` と `pytest` を回せる状態にした。 | GitHub Actions による Push 時の自動テスト（CI）。 |

---

## 6. このモデルの限界と使ってはいけない範囲

- 想定用途：予知保全パイプラインにおけるデータ検証・リーク防止・評価ゲートの動作確認用プロトタイプ。
- 使ってはいけない用途：実際の工場設備や機械の安全制御、自動停止の判断への直接利用は不可。
- わかっている限界：
  1. 合成データである点：AI4I 2020 はシミュレーションで作られた合成データであり、実機センサーのノイズや通信欠損、時間経過による劣化までは再現していない。
  2. 見逃しと誤警報のバランス：テスト2,000件（故障68件）に対し、初期の分類しきい値（0.5）では故障の見逃し（FN）が 22件、誤警報（FP）が 15件 残っている。実運用を想定するなら、故障を見逃したときの損害と誤点検の手間を比べてしきい値を決め直す必要がある。
  3. 故障の種類までは出していない：リーク5列を落として「故障したか（0/1）」だけ予測しているため、どの故障モードかまでは判別しない。
  4. 時系列を考慮していない：元データに時刻列がないためランダム層化分割を使っており、過去データで学習して未来を予測する評価にはなっていない。

---

## 7. 実際に詰まった箇所と対処ログ（抜粋）

開発中に詰まった内容と解決手順は `docs/dev_log.md` に記録している。主なものは以下のとおり。

1. Windows PowerShell で KFP ローカル実行が動かない（Day 3）
   - 現象：`[WinError 2] 指定されたファイルが見つかりません` で停止（KFPのローカル実行が Linux の `sh` を前提としているため。YAMLコンパイルだけならWindowsでも通った）。
   - 対処：WSL2（Ubuntu）を導入してリポジトリを移行し、`uv add --dev pip` を追加したことで約1.3秒で通るようになった。
2. KFP 2.18系と `from __future__ import annotations` の衝突（Day 4）
   - 現象：`pipelines/kfp_pipeline.py` 先頭にこの1行を入れていたため、`@dsl.component` 読み込み時に `TypeError` で停止（KFPの既知バグ Issue #15915）。
   - 対処：該当の1行を削除して解決。
3. KFPの複数出力コンポーネントの参照ミス（Day 3）
   - 現象：出力が2つ以上ある工程で `.output` と書き `AttributeError`。
   - 対処：`.outputs["Output"]` のように名前指定へ修正。
4. `ruff --fix` で直らない行長オーバー（Day 3）
   - 現象：日本語が半角2文字幅で数えられて88幅を超え、自動修正では折り返されなかった。
   - 対処：エラーメッセージとコメントを手動で2行に分割。
5. 操作ミスによる手戻り（Day 1・3・4）
   - VS Codeを複数フォルダ開きにして `.venv` を選べなかった件や、壊れCSV作成コマンドをファイル本文に保存して `ParserError` を出した件があり、以降は単一フォルダ運用とコミット前の `git status` / `git diff` 確認を毎回挟むようにした。

---

## 8. 手元での再現手順

### 前提
- `uv` がインストールされていること
- `pytest`・`ruff`・普通のPython版・KFPのYAMLコンパイルは Windows / Linux / macOS で動作するが、KFPのローカル実行（`--mode local`）は Linux または WSL2（Ubuntu）環境が必要。

### 1. クローンと環境同期
```bash
git clone https://github.com/kinos2/pdm-mlops-pipeline.git
cd pdm-mlops-pipeline
uv sync
```
※`uv sync` はデフォルトで開発用ツール（`pytest`, `ruff`, `pip`）もまとめて入る。

### 2. コードチェックと自動テスト（25本）
```bash
uv run ruff check .
uv run pytest -v
```

### 3. 普通のPython版での一気通貫実行
```bash
uv run python scripts/run_local_python.py
```

### 4. KFP v2 パイプラインのコンパイルとローカル実行（WSL2 / Linux）
```bash
# 設計図 YAML（pipelines/compiled_pipeline.yaml）の生成
uv run python pipelines/kfp_pipeline.py --mode compile

# 実験A：正常データでのローカル実行（PASS）
uv run python pipelines/kfp_pipeline.py --mode local

# 実験C：厳しい基準でのゲート不合格確認（FAIL）
uv run python pipelines/kfp_pipeline.py --mode local --min-pr-auc 0.99 --min-recall 0.99
```

---

## 9. 今後の予定（第2段階）
- GitHub Actions で Push 時に `ruff` と `pytest` が自動で回るようにする
- Google Cloud で予算上限（Spend cap budgets）とアラートを設定した上で、コンパイル済みYAMLを最小回数だけ本番実行する
- コンテナ化（Container Component）により、`src/` と `pipelines/` の処理重複を解消する

