"""工程2: 二重リーク検査・層化分割・前処理付きモデルの学習と保存を行う。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from pdm_mlops_pipeline.config import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    LEAKAGE_COLUMNS,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
)


def assert_no_leakage_columns(df: pd.DataFrame) -> None:
    """工程1をバイパスされてもリーク列で学習しないための二重防御。"""
    found = [col for col in LEAKAGE_COLUMNS if col in df.columns]
    if found:
        raise ValueError(
            f"ターゲットリーク列が含まれているため学習を拒否しました: {found}"
        )


def build_training_pipeline(random_state: int = RANDOM_STATE) -> Pipeline:
    """カテゴリ変換とランダムフォレストを1本にまとめたPipelineを構築する。"""
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
            ("num", "passthrough", NUMERIC_FEATURES),
        ]
    )

    classifier = RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def run_training(
    validated_csv_path: str | Path,
    model_output_path: str | Path,
    test_csv_output_path: str | Path,
    random_state: int = RANDOM_STATE,
    test_size: float = TEST_SIZE,
) -> dict[str, Any]:
    """検証済みCSVを読み込み、層化分割・学習を行い、モデルとテストCSVを保存する。"""
    in_path = Path(validated_csv_path)
    if not in_path.exists():
        raise FileNotFoundError(f"検証済みCSVが見つかりません: {in_path}")

    df = pd.read_csv(in_path)
    assert_no_leakage_columns(df)

    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].astype(int).copy()

    # 必ず前処理の前に層化分割を実施（Split-First原則）
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    pipeline = build_training_pipeline(random_state=random_state)
    pipeline.fit(X_train, y_train)

    # モデルをjoblib形式で保存
    model_path = Path(model_output_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)

    # ホールドアウトしたテストデータを次工程（評価）用に保存
    test_df = X_test.copy()
    test_df[TARGET_COLUMN] = y_test.values
    test_path = Path(test_csv_output_path)
    test_path.parent.mkdir(parents=True, exist_ok=True)
    test_df.to_csv(test_path, index=False)

    
    return {
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "train_failure_count": int(y_train.sum()),
        "test_failure_count": int(y_test.sum()),
        "model_path": str(model_path),
        "test_csv_path": str(test_path),
    }