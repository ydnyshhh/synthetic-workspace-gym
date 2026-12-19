from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from synthetic_workspace_gym.evaluators.registry import get_evaluator
from synthetic_workspace_gym.generators.registry import get_generator
from synthetic_workspace_gym.utils.io import read_json


class PipelineMalformedCountTests(unittest.TestCase):
    def test_invalid_job_count_receives_partial_credit(self) -> None:
        generator = get_generator("pipeline")
        for scenario in ("artifact_stitch_pipeline", "team_hours_pipeline"):
            with self.subTest(scenario=scenario), TemporaryDirectory() as temporary:
                spec = generator.sample_spec(5, 42, scenario_id=scenario)
                bundle = generator.generate_instance(spec, Path(temporary), validate=False)
                config = read_json(bundle.hidden_root / "evaluator_config.json")
                rows = read_json(bundle.hidden_root / "expected_output.json")
                rows[0]["job_count"] = "unknown"
                (bundle.visible_root / config["entrypoint"]).write_text(
                    "from pathlib import Path\n"
                    f"output = Path({config['required_output_path']!r})\n"
                    "output.parent.mkdir(parents=True, exist_ok=True)\n"
                    f"output.write_text({json.dumps(rows)!r}, encoding='utf-8')\n",
                    encoding="utf-8",
                )
                evaluator = get_evaluator(bundle.manifest.family, bundle.manifest.evaluator_entrypoint)
                result = evaluator.evaluate(bundle.visible_root, bundle.manifest, bundle.hidden_root)

                self.assertFalse(result.success)
                self.assertGreater(result.score, 0.0)
                self.assertLess(result.score, 1.0)
                self.assertEqual(result.subscores["capability_row_schema"], 0.0)
                self.assertEqual(result.subscores["capability_filtering"], 0.0)
