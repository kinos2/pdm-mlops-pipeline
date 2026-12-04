"""工程2（train.py）の二重リーク防御・層化分割・再現性テスト。"""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import pytest

from pdm_mlops_pipeline.config import FEATURE_COLUMNS, TARGET_COLUMN
from pdm_mlops_pipeline.train import assert_no_leakage_columns, run_training


def make_clean_df(n_rows: int = 40) -> pd.DataFrame:
    """工程1を通過済みのクリーンなミニデータ（40行・故障8件＝20%）を作る。"""
    rows = []
    for i in range(n_rows):
        # 40行中8件を故障にすることで test_size=0.2 の層化分割が train=6 / test=2 に綺麗に割れる  # noqa: E501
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


def test_assert_no_leakage_columns_passes_on_clean_df() -> None:
    """リーク列を含まないクリーンデータなら例外なく通過すること。"""
    df = make_clean_df()
    assert_no_leakage_columns(df)


def test_assert_no_leakage_columns_raises_on_leak_column() -> None:
    """TWFなどのターゲットリーク列が含まれていたら学習前に拒否すること。"""
    df = make_clean_df()
    df["TWF"] = df["Machine failure"]

    with pytest.raises(
        ValueError, match="ターゲットリーク列が含まれているため学習を拒否しました"
    ):  # noqa: E501
        assert_no_leakage_columns(df)


def test_run_training_trains_saves_model_and_stratified_test_csv(
    tmp_path: Path,
) -> None:
    """層化分割・学習・モデル保存・テストCSV保存が一気通貫で成功すること。"""
    validated_csv = tmp_path / "validated.csv"
    model_path = tmp_path / "artifacts" / "model.joblib"
    test_csv = tmp_path / "artifacts" / "test.csv"
    make_clean_df(n_rows=40).to_csv(validated_csv, index=False)

    summary = run_training(
        validated_csv_path=validated_csv,
        model_output_path=model_path,
        test_csv_output_path=test_csv,
        random_state=42,
        test_size=0.2,
    )

    assert model_path.exists()
    assert test_csv.exists()
    # 40行・故障8件を 8:2 層化分割 → train 32行(故障6), test 8行(故障2)
    assert summary["train_rows"] == 32
    assert summary["test_rows"] == 8
    assert summary["train_failure_count"] == 6
    assert summary["test_failure_count"] == 2

    saved_test_df = pd.read_csv(test_csv)
    assert list(saved_test_df.columns) == FEATURE_COLUMNS + [TARGET_COLUMN]
    assert len(saved_test_df) == 8


def test_run_training_rejects_leakage_csv_without_writing_outputs(
    tmp_path: Path,
) -> None:
    """工程1を迂回してリーク列付きCSVが渡されても停止し、モデル等を作らないこと。"""
    df = make_clean_df()
    df["HDF"] = df["Machine failure"]
    bad_csv = tmp_path / "leaky.csv"
    model_path = tmp_path / "model.joblib"
    test_csv = tmp_path / "test.csv"
    df.to_csv(bad_csv, index=False)

    with pytest.raises(ValueError, match="ターゲットリーク列"):
        run_training(
            validated_csv_path=bad_csv,
            model_output_path=model_path,
            test_csv_output_path=test_csv,
        )

    assert not model_path.exists()
    assert not test_csv.exists()


def test_run_training_raises_file_not_found_for_missing_csv(tmp_path: Path) -> None:
    """存在しない検証済みCSVパスで FileNotFoundError になること。"""
    with pytest.raises(FileNotFoundError, match="検証済みCSVが見つかりません"):
        run_training(
            validated_csv_path=tmp_path / "missing.csv",
            model_output_path=tmp_path / "model.joblib",
            test_csv_output_path=tmp_path / "test.csv",
        )


def test_run_training_is_reproducible_with_same_random_state(tmp_path: Path) -> None:
    """同じ乱数シードで2回学習したモデルが、同一テストデータに同じ予測確率を返すこと。"""
    validated_csv = tmp_path / "validated.csv"
    make_clean_df(n_rows=40).to_csv(validated_csv, index=False)

    model_path_1 = tmp_path / "run1" / "model.joblib"
    test_csv_1 = tmp_path / "run1" / "test.csv"
    model_path_2 = tmp_path / "run2" / "model.joblib"
    test_csv_2 = tmp_path / "run2" / "test.csv"

    run_training(validated_csv, model_path_1, test_csv_1, random_state=42)
    run_training(validated_csv, model_path_2, test_csv_2, random_state=42)

    model_1 = joblib.load(model_path_1)
    model_2 = joblib.load(model_path_2)
    X_test = pd.read_csv(test_csv_1)[FEATURE_COLUMNS]

    prob_1 = model_1.predict_proba(X_test)[:, 1]
    prob_2 = model_2.predict_proba(X_test)[:, 1]
    assert prob_1 == pytest.approx(prob_2)
