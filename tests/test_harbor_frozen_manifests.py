from __future__ import annotations

import json
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    ("manifest", "scenario", "difficulty", "seed", "split", "split_args"),
    [
        ("sft-easy-v1", "weekly_refund_rollup", 3, 23, "sft_train", []),
        (
            "rl-eval-v1",
            "supplier_restock_summary",
            4,
            220,
            "rl_eval",
            ["--split", "RL_EVAL"],
        ),
    ],
)
def test_export_packaged_curriculum_assignment(
    tmp_path: Path,
    manifest: str,
    scenario: str,
    difficulty: int,
    seed: int,
    split: str,
    split_args: list[str],
) -> None:
    output = tmp_path / "dataset"
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-P",
            "-m",
            "synthetic_workspace_gym.cli",
            "harbor",
            "export",
            "--output-dir",
            str(output),
            "--frozen-manifest",
            manifest,
            "--families",
            "tabular",
            "--scenario",
            scenario,
            "--difficulties",
            str(difficulty),
            "--seeds",
            str(seed),
            *split_args,
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["task_count"] == 1
    (task_config,) = output.glob("*/task.toml")
    metadata = tomllib.loads(task_config.read_text(encoding="utf-8"))["metadata"]
    assert metadata["split"] == split
    assert (
        metadata["task_id"] == f"swg.{split}.tabular.{scenario}.d{difficulty}.s{seed}"
    )
