"""KFP v2のコンパイルとローカル実行を最小構成で疎通確認するスクリプト。"""

from pathlib import Path

from kfp import compiler, dsl, local
from kfp.dsl import Dataset, Input, Metrics, Output


# 作業台1: 文字列を受け取り、2行だけのミニCSVを箱（Output[Dataset]）へ書き出す
@dsl.component(base_image="python:3.11-slim")
def create_sample_data(message: str, out_dataset: Output[Dataset]) -> int:
    import pandas as pd  # 鉄則: KFPコンポーネント内のimportは関数の中に書く

    df = pd.DataFrame({"msg": [message, message], "value": [10, 20]})
    df.to_csv(out_dataset.path, index=False)
    print(f"[Step 1] Wrote CSV to: {out_dataset.path}")
    return len(df)


# 作業台2: 作業台1の箱（Input[Dataset]）を読み、平均値を成績表に記録する
@dsl.component(base_image="python:3.11-slim")
def summarize_data(
    in_dataset: Input[Dataset],
    row_count: int,
    metrics: Output[Metrics],
) -> float:
    import pandas as pd  # ここも関数の中に書く

    df = pd.read_csv(in_dataset.path)
    mean_val = float(df["value"].mean())
    metrics.log_metric("mean_value", mean_val)
    metrics.log_metric("row_count", float(row_count))
    print(f"[Step 2] rows={row_count}, mean={mean_val}")
    return mean_val


# ベルトコンベア全体（注意: 一番外の引数はstr/int/float等の基本型にする）
@dsl.pipeline(name="hello-kfp-local-check")
def hello_pipeline(message: str = "hello-pdm") -> float:
    # 鉄則: KFP v2は必ず「引数名=値（キーワード引数）」でつなぐ
    step1 = create_sample_data(message=message)
    step2 = summarize_data(
        in_dataset=step1.outputs["out_dataset"],
        row_count=step1.outputs["Output"],
    )
    return step2.outputs["Output"]


if __name__ == "__main__":
    out_dir = Path("local_outputs")
    out_dir.mkdir(exist_ok=True)

    # 1. 設計図（IR YAML）へのコンパイル確認
    yaml_path = str(out_dir / "hello_pipeline.yaml")
    compiler.Compiler().compile(
        pipeline_func=hello_pipeline,
        package_path=yaml_path,
    )
    print(f"[Compile OK] Generated: {yaml_path}")

    # 2. Docker不要・今のuv環境のまま手元でローカル試運転
    local.init(
        runner=local.SubprocessRunner(use_venv=False),
        pipeline_root=str(out_dir),
        raise_on_error=True,
    )
    task = hello_pipeline(message="mlops-test")
    print(f"[Local Run OK] Final output mean_value = {task.output}")
