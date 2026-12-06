# KFPローカル実行の3パターン実験メモ（Day 4）

## 実行環境
- WSL2 (Ubuntu) / Python 3.11 / `kfp>=2.18.2`（`SubprocessRunner(use_venv=False)`・Dockerコンテナは未使用）

## 実験A：正常データ＋いつもの基準（PR-AUC>=0.70, Recall>=0.50）
- 入力：`data/ai4i2020.csv`
- 結果：PASS（`"passed": true`）
- 実測スコア：PR-AUC=0.75944 / ROC-AUC=0.969587 / Precision=0.754098 / Recall=0.676471 / F1=0.713178 / Accuracy(参考)=0.9815
- 混同行列：TN=1917 / 誤警報(FP)=15件 / 見逃し(FN)=22件 / 故障検知(TP)=46件

## 実験B：わざと壊した異常データ
- 入力：`data/ai4i2020.csv` のコピーに欠損1件（`Air temperature [K]`）＋回転数 `-100`（`Rotational speed [rpm]`）を入れたCSV
- 結果：工程1（`validate_data_op`）で ValueError を出して緊急停止（`FAILURE`）
- 所要時間：0.847秒（05:02:23.539〜05:02:24.386）
- 確認できたこと：欠損値と物理範囲外の2点を同時に検知し、工程2（学習）・工程3（評価）は動かなかった

## 実験C：正常データ＋わざと厳しい基準（PR-AUC>=0.99, Recall>=0.99）
- 入力：`data/ai4i2020.csv`
- 結果：完走・FAIL（`[Local Run OK] パイプライン最終判定 (passed): False`）
- 所要時間：3.990秒（05:06:42.945〜05:06:46.935）
- 確認できたこと：工程3のゲートでPR-AUCとRecallの2件の基準未達理由がJSONに記録された

## 普通のPython版（Day 2）との比較
- 実験Aのスコアと混同行列は、Day 2の普通のPython版（`docs/model_evaluation_memo.md`）と全項目で完全一致した
- 普通のPython版からKFP版へ移したときに、処理や計算結果がズレずに再現できていることを確認できた