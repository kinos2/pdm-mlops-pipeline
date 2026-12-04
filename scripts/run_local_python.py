"""普通のPythonで3工程（検証→学習→評価ゲート）を一気通貫実行するランナー。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pdm_mlops_pipeline.config import DEFAULT_MIN_PR_AUC, DEFAULT_MIN_RECALL
from pdm_mlops_pipeline.evaluate import run_evaluation
from pdm_mlops_pipeline.train import run_training
from pdm_mlops_pipeline.validate import run_validation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="予知保全MLパイプライン（Pythonローカル版）"
    )
    parser.add_argument("--input-csv", type=Path, default=Path("data/ai4i2020.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/run_python"))
    parser.add_argument("--min-pr-auc", type=float, default=DEFAULT_MIN_PR_AUC)
    parser.add_argument("--min-recall", type=float, default=DEFAULT_MIN_RECALL)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== [Step 1/3] データ検証を開始 ===")
    val_report = run_validation(
        input_csv_path=args.input_csv,
        validated_csv_path=out_dir / "validated.csv",
        report_json_path=out_dir / "validation_report.json",
    )
    print(
        f"検証結果: {val_report['status']} (行数: {val_report['row_count']}, 故障件数: {val_report['failure_count']})"  # noqa: E501
    )

    print("\n=== [Step 2/3] モデル学習を開始 ===")
    train_summary = run_training(
        validated_csv_path=out_dir / "validated.csv",
        model_output_path=out_dir / "model.joblib",
        test_csv_output_path=out_dir / "test_data.csv",
    )
    print(
        f"学習完了: train={train_summary['train_rows']}行, test={train_summary['test_rows']}行"  # noqa: E501
    )

    print("\n=== [Step 3/3] 評価＆合格判定ゲートを開始 ===")
    eval_report = run_evaluation(
        model_path=out_dir / "model.joblib",
        test_csv_path=out_dir / "test_data.csv",
        report_json_path=out_dir / "gate_report.json",
        min_pr_auc=args.min_pr_auc,
        min_recall=args.min_recall,
    )
    print(json.dumps(eval_report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
