import pandas as pd

df = pd.read_csv("data/ai4i2020.csv")

print("=== 1. 行数と列数 ===")
print(df.shape)

print("\n=== 2. 実際の列名一覧（スペースや記号もそのまま確認） ===")
for i, col in enumerate(df.columns):
    print(f"{i}: {col!r}")

print("\n=== 3. 欠損値（空欄）の件数 ===")
print(df.isna().sum())

print("\n=== 4. 目的変数 Machine failure の内訳（件数と割合） ===")
print(df["Machine failure"].value_counts())
print(df["Machine failure"].value_counts(normalize=True))

print("\n=== 5. Type列のカテゴリ内訳 ===")
print(df["Type"].value_counts())

print("\n=== 6. 数値列の最小値・最大値・平均（異常値チェックの基準作り） ===")
print(df.describe().T[["min", "mean", "max"]])

print("\n=== 7. リーク5列のどれかが1の行数 vs Machine failureが1の行数 ===")
leak_cols = ["TWF", "HDF", "PWF", "OSF", "RNF"]
any_failure_mode = (df[leak_cols].sum(axis=1) > 0).astype(int)
mismatch = (any_failure_mode != df["Machine failure"]).sum()
print(f"リーク5列のORとMachine failureが食い違う行数: {mismatch} 件")
