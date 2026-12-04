"""工程1: 入力データの品質検証を行い、異常データ検知時にパイプラインを停止する。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from pdm_mlops_pipeline.config import (
    ALLOWED_TARGETS,
    ALLOWED_TYPES,
    DROP_COLUMNS,
    FEATURE_COLUMNS,
    MIN_ROW_COUNT,
    NUMERIC_BOUNDS,
    NUMERIC_FEATURES,
    REQUIRED_INPUT_COLUMNS,
    TARGET_COLUMN,
)


def validate_dataframe(
    df: pd.DataFrame, min_rows: int = MIN_ROW_COUNT
) -> dict[str, Any]:
    """DataFrameを検証し、1つでも異常があれば原因を明示してValueErrorで停止する。"""
    errors: list[str] = []

    # 1. 必須列の存在チェック
    missing_cols = [col for col in REQUIRED_INPUT_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"必須列が欠落しています: {missing_cols}")

    # 2. 行数チェック
    row_count = len(df)
    if row_count < min_rows:
        errors.append(f"行数が不足しています: {row_count}行 (最小要件: {min_rows}行)")

    # 3. 欠損値（NaN）チェック（必須列のみ対象）
    null_counts = df[REQUIRED_INPUT_COLUMNS].isna().sum()
    cols_with_nulls = {col: int(cnt) for col, cnt in null_counts.items() if cnt > 0}
    if cols_with_nulls:
        errors.append(f"欠損値（NaN）が検出されました: {cols_with_nulls}")

    # 4. カテゴリ列（Type）の型と許可値チェック（pandas 2.x/3.x両対応）
    if not pd.api.types.is_string_dtype(df["Type"]):
        errors.append(f"'Type'列の型が文字列ではありません: {df['Type'].dtype}")
    else:
        invalid_types = sorted(set(df["Type"].dropna().unique()) - ALLOWED_TYPES)
        if invalid_types:
            errors.append(
                f"'Type'列に不正なカテゴリ値が含まれています: {invalid_types}"
            )

    # 5. 数値列の型と物理的範囲チェック
    for col in NUMERIC_FEATURES:
        if not pd.api.types.is_numeric_dtype(df[col]):
            errors.append(f"'{col}'列が数値型ではありません: {df[col].dtype}")
            continue
        low, high = NUMERIC_BOUNDS[col]
        out_of_range = df[(df[col] < low) | (df[col] > high)]
        if not out_of_range.empty:
            errors.append(
                f"'{col}'列に物理的許容範囲外 [{low}, {high}] の値が "
                f"{len(out_of_range)}件 あります "
                f"(min={float(df[col].min())}, max={float(df[col].max())})"
            )

    # 6. 正解ラベル（Machine failure）の2値チェック
    if not pd.api.types.is_numeric_dtype(df[TARGET_COLUMN]):
        errors.append(f"'{TARGET_COLUMN}'列が数値型ではありません")
    else:
        unique_targets = set(df[TARGET_COLUMN].dropna().unique())
        if not unique_targets.issubset(ALLOWED_TARGETS):
            errors.append(
                f"'{TARGET_COLUMN}'列に許可外のラベルが含まれています: {sorted(unique_targets)}"  # noqa: E501
            )

    # 異常が1つでもあれば、全違反理由をまとめて緊急停止
    if errors:
        raise ValueError(
            "データ検証に失敗したため処理を停止します:\n- " + "\n- ".join(errors)
        )

    failure_count = int((df[TARGET_COLUMN] == 1).sum())
    failure_rate = float(failure_count / row_count) if row_count > 0 else 0.0

    return {
        "status": "PASSED",
        "row_count": int(row_count),
        "failure_count": failure_count,
        "failure_rate": round(failure_rate, 6),
        "dropped_columns_present": [col for col in DROP_COLUMNS if col in df.columns],
        "retained_columns": FEATURE_COLUMNS + [TARGET_COLUMN],
    }


def run_validation(
    input_csv_path: str | Path,
    validated_csv_path: str | Path,
    report_json_path: str | Path,
    min_rows: int = MIN_ROW_COUNT,
) -> dict[str, Any]:
    """CSVを読み込み、検証後にリーク列・ID列を除外した安全なCSVとレポートを出力する。"""
    input_path = Path(input_csv_path)
    if not input_path.exists():
        raise FileNotFoundError(f"入力CSVが見つかりません: {input_path}")

    df = pd.read_csv(input_path)
    report = validate_dataframe(df, min_rows=min_rows)

    # リーク列（TWF〜RNF）とID列を除外し、安全な列だけをコピーして保存（pandas 3.x CoW対応）  # noqa: E501
    clean_df = df[FEATURE_COLUMNS + [TARGET_COLUMN]].copy()

    out_csv = Path(validated_csv_path)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(out_csv, index=False)

    out_report = Path(report_json_path)
    out_report.parent.mkdir(parents=True, exist_ok=True)
    with out_report.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    return report
