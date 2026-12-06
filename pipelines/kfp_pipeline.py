"""AI4I 2020 予知保全モデルの KFP v2 パイプライン定義・コンパイル・ローカル実行。"""

import argparse
from pathlib import Path

from kfp import compiler, dsl, local
from kfp.dsl import Artifact, Dataset, Input, Metrics, Model, Output

BASE_IMAGE = "python:3.11-slim"
COMPONENT_PACKAGES = [
    "pandas>=3.1.1",
    "scikit-learn>=1.9.1",
    "joblib",
]


@dsl.component(base_image=BASE_IMAGE, packages_to_install=COMPONENT_PACKAGES)
def validate_data_op(
    input_csv_path: str,
    min_rows: int,
    validated_dataset: Output[Dataset],
    validation_report: Output[Artifact],
) -> None:
    """工程1: 入力CSVを検証し、異常があれば停止。問題なければ安全なCSVを出力する。"""
    import json
    from pathlib import Path

    import pandas as pd

    categorical_features = ["Type"]
    numeric_features = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
    ]
    feature_columns = categorical_features + numeric_features
    target_column = "Machine failure"
    drop_columns = ["UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"]
    required_columns = feature_columns + [target_column]

    allowed_types = {"L", "M", "H"}
    allowed_targets = {0, 1}
    numeric_bounds = {
        "Air temperature [K]": (200.0, 400.0),
        "Process temperature [K]": (200.0, 450.0),
        "Rotational speed [rpm]": (1.0, 10000.0),
        "Torque [Nm]": (0.0, 500.0),
        "Tool wear [min]": (0.0, 1000.0),
    }

    in_path = Path(input_csv_path)
    if not in_path.exists():
        raise FileNotFoundError(f"入力CSVが見つかりません: {in_path}")

    df = pd.read_csv(in_path)
    errors: list[str] = []

    # 1. 必須列チェック
    missing_cols = [col for col in required_columns if col not in df.columns]
    if missing_cols:
        raise ValueError(f"必須列が欠落しています: {missing_cols}")

    # 2. 行数チェック
    row_count = len(df)
    if row_count < min_rows:
        errors.append(f"行数が不足しています: {row_count}行 (最小要件: {min_rows}行)")

    # 3. 欠損値チェック
    null_counts = df[required_columns].isna().sum()
    cols_with_nulls = {col: int(cnt) for col, cnt in null_counts.items() if cnt > 0}
    if cols_with_nulls:
        errors.append(f"欠損値（NaN）が検出されました: {cols_with_nulls}")

    # 4. Type列チェック
    if not pd.api.types.is_string_dtype(df["Type"]):
        errors.append(f"'Type'列の型が文字列ではありません: {df['Type'].dtype}")
    else:
        invalid_types = sorted(set(df["Type"].dropna().unique()) - allowed_types)
        if invalid_types:
            errors.append(
                f"'Type'列に不正なカテゴリ値が含まれています: {invalid_types}"
            )

    # 5. 数値列の型・物理範囲チェック
    for col in numeric_features:
        if not pd.api.types.is_numeric_dtype(df[col]):
            errors.append(f"'{col}'列が数値型ではありません: {df[col].dtype}")
            continue
        low, high = numeric_bounds[col]
        out_of_range = df[(df[col] < low) | (df[col] > high)]
        if not out_of_range.empty:
            errors.append(
                f"'{col}'列に物理的許容範囲外 [{low}, {high}] の値が "
                f"{len(out_of_range)}件 あります "
                f"(min={float(df[col].min())}, max={float(df[col].max())})"
            )

    # 6. 正解ラベルチェック
    if not pd.api.types.is_numeric_dtype(df[target_column]):
        errors.append(f"'{target_column}'列が数値型ではありません")
    else:
        unique_targets = set(df[target_column].dropna().unique())
        if not unique_targets.issubset(allowed_targets):
            bad_labels = sorted(unique_targets)
            errors.append(
                f"'{target_column}'列に許可外のラベルが含まれています: {bad_labels}"
            )

    if errors:
        raise ValueError(
            "データ検証に失敗したため処理を停止します:\n- " + "\n- ".join(errors)
        )

    failure_count = int((df[target_column] == 1).sum())
    failure_rate = float(failure_count / row_count) if row_count > 0 else 0.0
    report = {
        "status": "PASSED",
        "row_count": int(row_count),
        "failure_count": failure_count,
        "failure_rate": round(failure_rate, 6),
        "dropped_columns_present": [col for col in drop_columns if col in df.columns],
        "retained_columns": required_columns,
    }

    # ID列とリーク5列を落とした安全なCSVを次の工程へ渡す
    clean_df = df[required_columns].copy()
    clean_df.to_csv(validated_dataset.path, index=False)

    with open(validation_report.path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(
        f"[Step 1 OK] データ検証通過: {row_count}行 / 故障 {failure_count}件 "
        f"(除外列: {report['dropped_columns_present']})"
    )


@dsl.component(base_image=BASE_IMAGE, packages_to_install=COMPONENT_PACKAGES)
def train_model_op(
    validated_dataset: Input[Dataset],
    random_state: int,
    test_size: float,
    model_artifact: Output[Model],
    test_dataset: Output[Dataset],
) -> None:
    """工程2: リーク列を再検査し、層化分割とランダムフォレストの学習を行う。"""
    import joblib
    import pandas as pd
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder

    categorical_features = ["Type"]
    numeric_features = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
    ]
    feature_columns = categorical_features + numeric_features
    target_column = "Machine failure"
    leakage_columns = ["TWF", "HDF", "PWF", "OSF", "RNF"]

    df = pd.read_csv(validated_dataset.path)

    # 工程1をすり抜けてもリーク列で学習しないための二重チェック
    found_leak = [col for col in leakage_columns if col in df.columns]
    if found_leak:
        raise ValueError(
            f"ターゲットリーク列が含まれているため学習を拒否しました: {found_leak}"
        )

    X = df[feature_columns].copy()
    y = df[target_column].astype(int).copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_features,
            ),
            ("num", "passthrough", numeric_features),
        ]
    )
    classifier = RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )
    pipeline.fit(X_train, y_train)

    joblib.dump(pipeline, model_artifact.path)

    test_df = X_test.copy()
    test_df[target_column] = y_test.values
    test_df.to_csv(test_dataset.path, index=False)

    print(
        f"[Step 2 OK] 学習完了: train={len(X_train)}行(故障{int(y_train.sum())}件), "
        f"test={len(X_test)}行(故障{int(y_test.sum())}件)"
    )


@dsl.component(base_image=BASE_IMAGE, packages_to_install=COMPONENT_PACKAGES)
def evaluate_and_gate_op(
    model_artifact: Input[Model],
    test_dataset: Input[Dataset],
    min_pr_auc: float,
    min_recall: float,
    metrics: Output[Metrics],
    gate_report: Output[Artifact],
) -> bool:
    """工程3: テストデータでスコアを計測し、合格判定ゲートを通す。"""
    import json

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

    feature_columns = [
        "Type",
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
    ]
    target_column = "Machine failure"

    model = joblib.load(model_artifact.path)
    test_df = pd.read_csv(test_dataset.path)

    X_test = test_df[feature_columns]
    y_test = test_df[target_column].astype(int)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    pr_auc = float(average_precision_score(y_test, y_prob))
    roc_auc = float(roc_auc_score(y_test, y_prob)) if len(set(y_test)) > 1 else 0.0
    precision = float(precision_score(y_test, y_pred, zero_division=0))
    recall = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    accuracy = float(accuracy_score(y_test, y_pred))

    tn, fp, fn, tp = (
        int(v) for v in confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
    )

    failure_reasons: list[str] = []
    if pr_auc < min_pr_auc:
        failure_reasons.append(f"PR-AUC ({pr_auc:.4f}) < 基準値 ({min_pr_auc:.4f})")
    if recall < min_recall:
        failure_reasons.append(f"Recall ({recall:.4f}) < 基準値 ({min_recall:.4f})")

    passed = len(failure_reasons) == 0

    # KFPの成績表（Metrics）にも主要スコアを記録する
    metrics.log_metric("pr_auc", round(pr_auc, 6))
    metrics.log_metric("roc_auc", round(roc_auc, 6))
    metrics.log_metric("precision", round(precision, 6))
    metrics.log_metric("recall", round(recall, 6))
    metrics.log_metric("f1", round(f1, 6))
    metrics.log_metric("accuracy_reference_only", round(accuracy, 6))

    report = {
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

    with open(gate_report.path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("[Step 3 OK] 評価・合格判定レポート:")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return passed


@dsl.pipeline(
    name="ai4i-pdm-training-pipeline",
    description="AI4I 2020 予知保全データの検証・学習・合格判定パイプライン",
)
def pdm_training_pipeline(
    input_csv_path: str = "data/ai4i2020.csv",
    min_rows: int = 100,
    random_state: int = 42,
    test_size: float = 0.2,
    min_pr_auc: float = 0.70,
    min_recall: float = 0.50,
) -> bool:
    """工程1 → 工程2 → 工程3 を順番につないだパイプライン全体。"""
    step1 = validate_data_op(
        input_csv_path=input_csv_path,
        min_rows=min_rows,
    )
    step2 = train_model_op(
        validated_dataset=step1.outputs["validated_dataset"],
        random_state=random_state,
        test_size=test_size,
    )
    step3 = evaluate_and_gate_op(
        model_artifact=step2.outputs["model_artifact"],
        test_dataset=step2.outputs["test_dataset"],
        min_pr_auc=min_pr_auc,
        min_recall=min_recall,
    )
    return step3.outputs["Output"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AI4I 2020 KFP v2 パイプラインのコンパイル＆ローカル実行"
    )
    parser.add_argument(
        "--mode",
        choices=["compile", "local"],
        required=True,
        help="compile: YAML設計図を出力 / local: 手元で3工程を実行",
    )
    parser.add_argument("--input-csv", type=str, default="data/ai4i2020.csv")
    parser.add_argument("--min-rows", type=int, default=100)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--min-pr-auc", type=float, default=0.70)
    parser.add_argument("--min-recall", type=float, default=0.50)
    parser.add_argument(
        "--output-yaml",
        type=str,
        default="pipelines/compiled_pipeline.yaml",
    )
    parser.add_argument(
        "--pipeline-root",
        type=str,
        default="local_outputs/kfp_runs",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.mode == "compile":
        out_yaml = Path(args.output_yaml)
        out_yaml.parent.mkdir(parents=True, exist_ok=True)
        compiler.Compiler().compile(
            pipeline_func=pdm_training_pipeline,
            package_path=str(out_yaml),
        )
        print(f"[Compile OK] 設計図YAMLを出力しました: {out_yaml}")
        return

    # ローカル実行時は作業場所ズレを防ぐため、CSVパスを絶対パスへ変換して渡す
    abs_csv = str(Path(args.input_csv).resolve())
    out_root = Path(args.pipeline_root)
    out_root.mkdir(parents=True, exist_ok=True)

    local.init(
        runner=local.SubprocessRunner(use_venv=False),
        pipeline_root=str(out_root),
        raise_on_error=True,
    )
    task = pdm_training_pipeline(
        input_csv_path=abs_csv,
        min_rows=args.min_rows,
        random_state=args.random_state,
        test_size=args.test_size,
        min_pr_auc=args.min_pr_auc,
        min_recall=args.min_recall,
    )
    print(f"[Local Run OK] パイプライン最終判定 (passed): {task.output}")


if __name__ == "__main__":
    main()
