"""KFP v2 パイプラインの YAML コンパイル動作を検証するテスト。"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def test_kfp_pipeline_compiles_to_yaml(tmp_path: Path) -> None:
    """--mode compile でYAMLが生成され、3工程が含まれること。"""
    out_yaml = tmp_path / "test_compiled_pipeline.yaml"

    result = subprocess.run(
        [
            sys.executable,
            "pipelines/kfp_pipeline.py",
            "--mode",
            "compile",
            "--output-yaml",
            str(out_yaml),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, f"コンパイル失敗:\n{result.stderr}"
    assert out_yaml.exists()

    yaml_text = out_yaml.read_text(encoding="utf-8")
    assert "ai4i-pdm-training-pipeline" in yaml_text
    assert "validate-data-op" in yaml_text
    assert "train-model-op" in yaml_text
    assert "evaluate-and-gate-op" in yaml_text
