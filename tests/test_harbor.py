from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tomllib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from synthetic_workspace_gym.generators.registry import get_generator, list_generators
from synthetic_workspace_gym.harbor.export import existing_environments, export_dataset
from synthetic_workspace_gym.prime.verifier import verify_workspace
from synthetic_workspace_gym.utils.io import write_json


class HarborExportTests(unittest.TestCase):
    def test_standalone_verifiers_match_swg_scores(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            generated = root / "generated"
            for family in list_generators():
                generator = get_generator(family)
                spec = generator.sample_spec(difficulty=5, seed=42)
                generator.generate_instance(spec, generated, validate=False)

            dataset = root / "dataset"
            self.assertEqual(
                export_dataset(dataset, existing_environments(generated)),
                len(list_generators()),
            )

            for task in dataset.iterdir():
                with self.subTest(task=task.name):
                    config = tomllib.loads(
                        (task / "task.toml").read_text(encoding="utf-8")
                    )
                    self.assertEqual(config["artifacts"], ["/workspace"])
                    self.assertEqual(config["verifier"]["environment_mode"], "separate")
                    self.assertEqual(
                        config["verifier"]["environment"]["network_mode"], "no-network"
                    )
                    self.assertNotIn(b"\r", (task / "tests/test.sh").read_bytes())
                    source = generated / config["metadata"]["env_id"]
                    visible = task / "environment/workspace"
                    self.assertEqual(
                        {path.relative_to(visible) for path in visible.rglob("*")},
                        {
                            path.relative_to(source / "visible")
                            for path in (source / "visible").rglob("*")
                        },
                    )
                    verifier_manifest = json.loads(
                        (task / "tests/manifest.json").read_bytes()
                    )
                    self.assertNotIn("reference_solution", verifier_manifest)
                    initial = verify_workspace(
                        source, shutil.copytree(visible, root / "swg" / task.name)
                    )
                    harbor_workspace = shutil.copytree(
                        visible, root / "harbor" / task.name
                    )
                    self.assertEqual(
                        self._score(task, harbor_workspace), initial["score"]
                    )
                    self.assertLess(initial["score"], 1.0)

                    solved_workspace = shutil.copytree(
                        visible, root / "solved" / task.name
                    )
                    shutil.copytree(
                        task / "solution/files", solved_workspace, dirs_exist_ok=True
                    )
                    self.assertEqual(self._score(task, solved_workspace), 1.0)

    def test_branch_snapshots_have_distinct_task_ids_and_optional_solutions(
        self,
    ) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            generator = get_generator("tabular")
            bundle = generator.generate_instance(
                generator.sample_spec(difficulty=1, seed=42), root, validate=False
            )
            pack = root / "pack" / "environments"
            for task_id in ("swg-cf-first", "swg-cf-second"):
                branch = pack / task_id
                shutil.copytree(bundle.root, branch)
                write_json(
                    branch / "branch.json",
                    {"task_id": task_id, "time_limit_seconds": 30},
                )

            dataset = root / "dataset"
            self.assertEqual(
                export_dataset(
                    dataset, existing_environments(pack.parent), include_solution=False
                ),
                2,
            )
            for task in dataset.iterdir():
                config = tomllib.loads((task / "task.toml").read_text(encoding="utf-8"))
                self.assertEqual(config["metadata"]["task_id"], task.name)
                self.assertEqual(config["agent"]["timeout_sec"], 30)
                self.assertFalse((task / "solution").exists())

    @staticmethod
    def _score(task: Path, workspace: Path) -> float:
        result = subprocess.run(
            [sys.executable, "-E", str(task / "tests/verify.py"), str(workspace)],
            cwd=task,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if result.returncode:
            raise AssertionError(result.stderr)
        return float(result.stdout)
