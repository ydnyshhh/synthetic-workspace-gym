from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

from synthetic_workspace_gym.evaluators.registry import get_evaluator
from synthetic_workspace_gym.schemas import EnvironmentManifest, EvaluatorResult


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("workspace", type=Path)
    args = parser.parse_args()
    tests = Path(__file__).resolve().parent
    manifest = EnvironmentManifest.from_dict(
        json.loads((tests / "manifest.json").read_bytes())
    )
    evaluator = get_evaluator(
        manifest.family, evaluator_entrypoint=manifest.evaluator_entrypoint
    )
    try:
        result = evaluator.evaluate(args.workspace, manifest, tests / "hidden")
    except subprocess.TimeoutExpired:
        result = EvaluatorResult(success=False, score=0.0, failure_labels=["timeout"])
    score = float(result.score)
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError(f"Invalid SWG reward: {score}")
    print(json.dumps(result.to_dict(), default=str, sort_keys=True), file=sys.stderr)
    print(score)


if __name__ == "__main__":
    main()
