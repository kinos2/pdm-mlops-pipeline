"""工程3（evaluate.py）の評価指標算出・合格判定ゲート・ファイル連携テスト。"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from pdm_mlops_pipeline.evaluate import evaluate_predictions, run_evaluation
from pdm_mlops_pipeline.train import run_training


def make_clean_df(n_rows: int = 40) -> pd.DataFrame:
    """工程2→工程3の結合テスト用ミニデータ（40行・故障8件）を作る。"""
    rows = []
    for i in range(n_rows):
        failure = 1 if i % 5 == 0 else 0
        rows.append(
            {
                "Type": ["L", "M", "H"][i % 3],
                "Air temperature [K]": 298.0 + (i % 5) * 0.5,
                "Process temperature [K]": 308.5 + (i % 5) * 0.5,
                "Rotational speed [rpm]": 1400 + (i * 15) if failure == 0 else 2800 + i,
                "Torque [Nm]": 35.0 + (i % 10) if failure == 0 else 68.0 + (i % 5),
                "Tool wear [min]": (i * 4) if failure == 0 else 200 + i,
                "Machine failure": failure,
            }
        )
    return pd.DataFrame(rows)


# =========================================================================
# A. evaluate_predictions（評価ロジック＆ゲート判定単体）の高速テスト
# =========================================================================


def test_evaluate_predictions_passes_when_metrics_meet_thresholds() -> None:
    """PR-AUCとRecallがともに基準以上のときゲートがPASSになること。"""
    y_true = pd.Series([0, 0, 1, 1])
    y_pred = [0, 0, 1, 1]
    y_prob = [0.1, 0.2, 0.85, 0.95]

    report = evaluate_predictions(
        y_true=y_true,
        y_pred=y_pred,
        y_prob=y_prob,
        min_pr_auc=0.70,
        min_recall=0.50,
    )

    assert report["gate_status"] == "PASS"
    assert report["passed"] is True
    assert report["failure_reasons"] == []
    assert report["metrics"]["pr_auc"] == pytest.approx(1.0)
    assert report["metrics"]["recall"] == pytest.approx(1.0)
    assert report["confusion_matrix"] == {
        "true_negative": 2,
        "false_positive_false_alarm": 0,
        "false_negative_missed_failure": 0,
        "true_positive_detected_failure": 2,
    }


def test_evaluate_predictions_fails_when_both_metrics_below_thresholds() -> None:
    """PR-AUC・Recallの両方が基準未達のときFAILとなり、両理由が記録されること。"""
    y_true = pd.Series([0, 0, 1, 1])
    y_pred = [0, 0, 0, 0]  # 故障を全見逃し（Recall=0.0）
    y_prob = [0.9, 0.8, 0.2, 0.1]  # 確率の順位も逆転（PR-AUC低い）

    report = evaluate_predictions(
        y_true=y_true,
        y_pred=y_pred,
        y_prob=y_prob,
        min_pr_auc=0.70,
        min_recall=0.50,
    )

    assert report["gate_status"] == "FAIL"
    assert report["passed"] is False
    assert len(report["failure_reasons"]) == 2
    joined = " ".join(report["failure_reasons"])
    assert "PR-AUC" in joined
    assert "Recall" in joined
    assert report["confusion_matrix"]["false_negative_missed_failure"] == 2


def test_evaluate_predictions_fails_when_only_recall_below_threshold() -> None:
    """PR-AUCは合格でもRecallだけ未達ならFAILになり、Recall理由のみ記録されること。"""
    y_true = pd.Series([0, 0, 1, 1])
    y_pred = [0, 0, 0, 0]  # 予測ラベルは全0なので Recall=0.0（未達）
    y_prob = [0.1, 0.2, 0.4, 0.45]  # 確率の順位自体は完璧なので PR-AUC=1.0（合格）

    report = evaluate_predictions(
        y_true=y_true,
        y_pred=y_pred,
        y_prob=y_prob,
        min_pr_auc=0.70,
        min_recall=0.50,
    )

    assert report["gate_status"] == "FAIL"
    assert report["passed"] is False
    assert len(report["failure_reasons"]) == 1
    assert "Recall" in report["failure_reasons"][0]


# =========================================================================
# B. run_evaluation（工程2→工程3のファイル連携＆異常停止）のテスト
# =========================================================================


def test_run_evaluation_loads_model_and_writes_pass_and_fail_reports(
    tmp_path: Path,
) -> None:
    """run_trainingの出力を読み込み、閾値に応じてPASS/FAILレポートをJSON保存できること。"""
    validated_csv = tmp_path / "validated.csv"
    model_path = tmp_path / "model.joblib"
    test_csv = tmp_path / "test.csv"
    make_clean_df(n_rows=40).to_csv(validated_csv, index=False)

    run_training(validated_csv, model_path, test_csv, random_state=42)

    # 1. 緩い基準 → PASS
    pass_json = tmp_path / "reports" / "eval_pass.json"
    pass_report = run_evaluation(
        model_path=model_path,
        test_csv_path=test_csv,
        report_json_path=pass_json,
        min_pr_auc=0.0,
        min_recall=0.0,
    )
    assert pass_json.exists()
    assert pass_report["gate_status"] == "PASS"
    assert pass_report["passed"] is True
    assert json.loads(pass_json.read_text(encoding="utf-8")) == pass_report
    for key in [
        "pr_auc",
        "roc_auc",
        "precision",
        "recall",
        "f1",
        "accuracy_reference_only",
    ]:  # noqa: E501
        assert 0.0 <= pass_report["metrics"][key] <= 1.0

    # 2. 絶対に届かない厳しい基準 → FAIL
    fail_json = tmp_path / "reports" / "eval_fail.json"
    fail_report = run_evaluation(
        model_path=model_path,
        test_csv_path=test_csv,
        report_json_path=fail_json,
        min_pr_auc=1.01,
        min_recall=1.01,
    )
    assert fail_json.exists()
    assert fail_report["gate_status"] == "FAIL"
    assert fail_report["passed"] is False
    assert len(fail_report["failure_reasons"]) == 2


def test_run_evaluation_raises_file_not_found_for_missing_model(tmp_path: Path) -> None:
    """モデルファイルが存在しない場合に FileNotFoundError で停止すること。"""
    test_csv = tmp_path / "test.csv"
    make_clean_df(n_rows=10).to_csv(test_csv, index=False)

    with pytest.raises(FileNotFoundError, match="モデルファイルが見つかりません"):
        run_evaluation(
            model_path=tmp_path / "no_model.joblib",
            test_csv_path=test_csv,
            report_json_path=tmp_path / "report.json",
        )


def test_run_evaluation_raises_file_not_found_for_missing_test_csv(
    tmp_path: Path,
) -> None:
    """テストCSVが存在しない場合に FileNotFoundError で停止すること。"""
    dummy_model = tmp_path / "model.joblib"
    dummy_model.write_bytes(b"dummy")

    with pytest.raises(FileNotFoundError, match="テストCSVが見つかりません"):
        run_evaluation(
            model_path=dummy_model,
            test_csv_path=tmp_path / "no_test.csv",
            report_json_path=tmp_path / "report.json",
        )
