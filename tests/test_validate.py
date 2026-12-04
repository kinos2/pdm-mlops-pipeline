"""工程1（validate.py）の正常系・異常系自動テスト。"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from pdm_mlops_pipeline.validate import run_validation, validate_dataframe


def make_valid_df(n_rows: int = 20) -> pd.DataFrame:
    """AI4I 2020と同じ14列構造の最小・正常データを作成するヘルパー。"""
    rows = []
    for i in range(n_rows):
        failure = 1 if i < 4 else 0  # 20行中4件が故障（故障率 0.2）
        rows.append(
            {
                "UDI": i + 1,
                "Product ID": f"M{10000 + i}",
                "Type": "M" if i % 2 == 0 else "L",
                "Air temperature [K]": 298.1,
                "Process temperature [K]": 308.6,
                "Rotational speed [rpm]": 1551,
                "Torque [Nm]": 42.8,
                "Tool wear [min]": 10 + i,
                "Machine failure": failure,
                "TWF": failure,
                "HDF": 0,
                "PWF": 0,
                "OSF": 0,
                "RNF": 0,
            }
        )
    return pd.DataFrame(rows)


# =========================================================================
# A. run_validation（ファイル入出力・リーク列除去・レポート出力）のテスト
# =========================================================================


def test_run_validation_passes_drops_leak_columns_and_writes_report(
    tmp_path: Path,
) -> None:
    """正常CSVが通過し、ID・リーク5列が除外されたCSVと正確なJSONレポートが出力されること。"""
    input_csv = tmp_path / "valid.csv"
    output_csv = tmp_path / "out" / "validated.csv"
    report_json = tmp_path / "out" / "validation_report.json"
    make_valid_df(n_rows=20).to_csv(input_csv, index=False)

    report = run_validation(
        input_csv_path=input_csv,
        validated_csv_path=output_csv,
        report_json_path=report_json,
        min_rows=10,
    )

    # 1. 出力ファイルが両方生成されていること
    assert output_csv.exists()
    assert report_json.exists()

    # 2. 出力CSVにID列とリーク5列が一切残っていないこと
    out_df = pd.read_csv(output_csv)
    assert len(out_df) == 20
    for forbidden in ["UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"]:
        assert forbidden not in out_df.columns

    # 3. 戻り値と保存JSONの中身が一致し、統計値が正しいこと
    saved_report = json.loads(report_json.read_text(encoding="utf-8"))
    assert saved_report == report
    assert saved_report["status"] == "PASSED"
    assert saved_report["row_count"] == 20
    assert saved_report["failure_count"] == 4
    assert saved_report["failure_rate"] == pytest.approx(0.2)
    assert set(saved_report["dropped_columns_present"]) >= {
        "UDI",
        "Product ID",
        "TWF",
        "HDF",
        "PWF",
        "OSF",
        "RNF",
    }


def test_run_validation_raises_file_not_found_for_missing_csv(tmp_path: Path) -> None:
    """存在しないCSVパスを渡すと FileNotFoundError で停止すること。"""
    missing_csv = tmp_path / "does_not_exist.csv"

    with pytest.raises(FileNotFoundError, match="入力CSVが見つかりません"):
        run_validation(
            input_csv_path=missing_csv,
            validated_csv_path=tmp_path / "validated.csv",
            report_json_path=tmp_path / "report.json",
            min_rows=10,
        )


def test_run_validation_does_not_write_outputs_when_invalid(tmp_path: Path) -> None:
    """異常CSVを検知したら緊急停止し、汚染済みCSVやレポートが一切作られないこと。"""
    df = make_valid_df(n_rows=20)
    df.loc[0, "Rotational speed [rpm]"] = -100
    input_csv = tmp_path / "invalid.csv"
    output_csv = tmp_path / "validated.csv"
    report_json = tmp_path / "report.json"
    df.to_csv(input_csv, index=False)

    with pytest.raises(ValueError, match="物理的許容範囲外"):
        run_validation(
            input_csv_path=input_csv,
            validated_csv_path=output_csv,
            report_json_path=report_json,
            min_rows=10,
        )

    assert not output_csv.exists()
    assert not report_json.exists()


# =========================================================================
# B. validate_dataframe（各異常検知ルール単体）の高速テスト
# =========================================================================


def test_validate_dataframe_missing_required_column_raises() -> None:
    """必須列が1つ欠落しただけで即座に停止すること。"""
    df = make_valid_df().drop(columns=["Torque [Nm]"])

    with pytest.raises(ValueError, match="必須列が欠落しています"):
        validate_dataframe(df, min_rows=10)


def test_validate_dataframe_insufficient_rows_raises() -> None:
    """行数が最小要件に満たない場合に停止すること。"""
    df = make_valid_df(n_rows=5)

    with pytest.raises(ValueError, match="行数が不足しています"):
        validate_dataframe(df, min_rows=10)


def test_validate_dataframe_null_value_raises() -> None:
    """必須列に欠損値（NaN）が1件でも混入したら停止すること。"""
    df = make_valid_df()
    # float列にNoneを入れることでpandas 2.x/3.x両方で安全にNaN化
    df.loc[0, "Air temperature [K]"] = None

    with pytest.raises(ValueError, match="欠損値（NaN）が検出されました"):
        validate_dataframe(df, min_rows=10)


def test_validate_dataframe_invalid_type_category_raises() -> None:
    """Type列にL/M/H以外の不正なカテゴリ値が含まれていたら停止すること。"""
    df = make_valid_df()
    df.loc[0, "Type"] = "X"

    with pytest.raises(ValueError, match="不正なカテゴリ値が含まれています"):
        validate_dataframe(df, min_rows=10)


def test_validate_dataframe_non_string_type_column_raises() -> None:
    """Type列が文字列型でない（数値列になっている）場合に停止すること。"""
    df = make_valid_df()
    # pandas 3.xのstr型は異種代入でTypeErrorになるため列ごと差し替える
    df["Type"] = [123] * len(df)

    with pytest.raises(ValueError, match="型が文字列ではありません"):
        validate_dataframe(df, min_rows=10)


def test_validate_dataframe_non_numeric_feature_column_raises() -> None:
    """数値特徴量列が文字列など非数値型になっていた場合に停止すること。"""
    df = make_valid_df()
    # pandas 3.x対応のため列ごと文字列に差し替える
    df["Torque [Nm]"] = ["bad_value"] * len(df)

    with pytest.raises(ValueError, match="数値型ではありません"):
        validate_dataframe(df, min_rows=10)


def test_validate_dataframe_out_of_range_numeric_raises() -> None:
    """物理的許容範囲外の値（負の回転数など）が混入したら停止すること。"""
    df = make_valid_df()
    df.loc[0, "Rotational speed [rpm]"] = -100

    with pytest.raises(ValueError, match="物理的許容範囲外"):
        validate_dataframe(df, min_rows=10)


def test_validate_dataframe_invalid_target_label_raises() -> None:
    """Machine failure列に0/1以外の許可外ラベルが混入したら停止すること。"""
    df = make_valid_df()
    df.loc[0, "Machine failure"] = 2

    with pytest.raises(ValueError, match="許可外のラベルが含まれています"):
        validate_dataframe(df, min_rows=10)


def test_validate_dataframe_reports_multiple_errors_at_once() -> None:
    """複数の異常が同時に起きたとき、1個目で止めず全違反理由をまとめて返すこと。"""
    df = make_valid_df(n_rows=5)  # 異常1: 行数不足
    df.loc[0, "Type"] = "Z"  # 異常2: 不正カテゴリ
    df.loc[0, "Rotational speed [rpm]"] = -50  # 異常3: 範囲外

    with pytest.raises(ValueError) as exc_info:
        validate_dataframe(df, min_rows=10)

    msg = str(exc_info.value)
    assert "行数が不足しています" in msg
    assert "不正なカテゴリ値が含まれています" in msg
    assert "物理的許容範囲外" in msg
