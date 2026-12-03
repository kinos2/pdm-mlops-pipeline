"""パイプライン全体で共有する定数・スキーマ・閾値の定義（作業標準書）。"""

# 特徴量として使う列（6列）
CATEGORICAL_FEATURES: list[str] = ["Type"]
NUMERIC_FEATURES: list[str] = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
FEATURE_COLUMNS: list[str] = CATEGORICAL_FEATURES + NUMERIC_FEATURES

# 予測対象（正解ラベル）
TARGET_COLUMN: str = "Machine failure"

# 学習前に必ず除外する列（ID列とデータリーク列）
ID_COLUMNS: list[str] = ["UDI", "Product ID"]
LEAKAGE_COLUMNS: list[str] = ["TWF", "HDF", "PWF", "OSF", "RNF"]
DROP_COLUMNS: list[str] = ID_COLUMNS + LEAKAGE_COLUMNS

# 入力生CSVに必須の列（これがないファイルは即エラー停止）
REQUIRED_INPUT_COLUMNS: list[str] = FEATURE_COLUMNS + [TARGET_COLUMN]

# 許可されるカテゴリ値とターゲット値
ALLOWED_TYPES: set[str] = {"L", "M", "H"}
ALLOWED_TARGETS: set[int] = {0, 1}

# 最小データ行数（少なすぎる異常ファイルでの学習を防ぐ）
MIN_ROW_COUNT: int = 100

# 物理的に許容するセンサー値の範囲 (下限, 上限)
# AI4I 2020の実測値域に対して、センサー異常（負値・絶対零度付近・異常高値）を弾く設定
NUMERIC_BOUNDS: dict[str, tuple[float, float]] = {
    "Air temperature [K]": (200.0, 400.0),
    "Process temperature [K]": (200.0, 450.0),
    "Rotational speed [rpm]": (1.0, 10000.0),
    "Torque [Nm]": (0.0, 500.0),
    "Tool wear [min]": (0.0, 1000.0),
}

# 再現性とデータ分割の固定設定
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.2

# 合格判定ゲートのデフォルト閾値（Block 5の実測スコアを見て意味を確認する）
DEFAULT_MIN_PR_AUC: float = 0.70
DEFAULT_MIN_RECALL: float = 0.50
