"""工程3: 学習済みモデルを評価し、品質基準に基づく合格判定ゲートを実行する。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from pdm_mlops_pipeline.config import (
    DEFAULT_MIN_PR_AUC,
    DEFAULT_MIN_RECALL,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
)


def evaluate_predictions(
    y_true: pd.Series,
    y_pred: Any,
    y_prob: Any,
    min_pr_auc: float = DEFAULT_MIN_PR_AUC,
    min_recall: float = DEFAULT_MIN_RECALL,
) -> dict[str, Any]:
    """評価指標を算出し、合格判定ゲートの結果を辞書で返す。"""
    pr_auc = float(average_precision_score(y_true, y_prob))
    roc_auc = float(roc_auc_score(y_true, y_prob)) if len(set(y_true)) > 1 else 0.0
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    accuracy = float(accuracy_score(y_true, y_pred))

    # labels=[0, 1] 固定で、小規模テストデータでも必ず4要素に分解できるようにする
    tn, fp, fn, tp = (
        int(v) for v in confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    )

    failure_reasons: list[str] = []
    if pr_auc < min_pr_auc:
        failure_reasons.append(f"PR-AUC ({pr_auc:.4f}) < 基準値 ({min_pr_auc:.4f})")
    if recall < min_recall:
        failure_reasons.append(f"Recall ({recall:.4f}) < 基準値 ({min_recall:.4f})")

    passed = len(failure_reasons) == 0

    return {
        "gate_status": "PASS" if passed else "FAIL",
        "passed": passed,
        "thresholds": {
            "min_pr_auc": float(min_pr_auc),
            "min_recall": float(min_recall),
        },
        "failure_reasons": failure_reasons,
        "metrics": {
            "pr_auc": round(pr_auc, 6),
            "roc_auc": round(roc_auc, 6),
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
            "accuracy_reference_only": round(accuracy, 6),
        },
        "confusion_matrix": {
            "true_negative": tn,
            "false_positive_false_alarm": fp,
            "false_negative_missed_failure": fn,
            "true_positive_detected_failure": tp,
        },
    }


def run_evaluation(
    model_path: str | Path,
    test_csv_path: str | Path,
    report_json_path: str | Path,
    min_pr_auc: float = DEFAULT_MIN_PR_AUC,
    min_recall: float = DEFAULT_MIN_RECALL,
) -> dict[str, Any]:
    """保存済みモデルとテストCSVを読み込み、評価＆ゲート判定レポートを保存する。"""
    m_path = Path(model_path)
    t_path = Path(test_csv_path)
    if not m_path.exists():
        raise FileNotFoundError(f"モデルファイルが見つかりません: {m_path}")
    if not t_path.exists():
        raise FileNotFoundError(f"テストCSVが見つかりません: {t_path}")

    # ※セキュリティ注記: 自パイプライン内で生成した信頼済みファイルのみロードする
    model = joblib.load(m_path)
    test_df = pd.read_csv(t_path)

    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df[TARGET_COLUMN].astype(int)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    report = evaluate_predictions(
        y_true=y_test,
        y_pred=y_pred,
        y_prob=y_prob,
        min_pr_auc=min_pr_auc,
        min_recall=min_recall,
    )

    out_path = Path(report_json_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    return report
