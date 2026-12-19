from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from synthetic_workspace_gym.evaluators.registry import get_evaluator
from synthetic_workspace_gym.generators.registry import get_generator
from synthetic_workspace_gym.utils.io import read_json


class PipelineDeterminismTests(unittest.TestCase):
    def test_exact_output_requires_deterministic_rerun_for_full_credit(self) -> None:
        with TemporaryDirectory() as temporary:
            generator = get_generator("pipeline")
            spec = generator.sample_spec(1, 42, scenario_id="team_hours_pipeline")
            bundle = generator.generate_instance(spec, Path(temporary), validate=False)
            config = read_json(bundle.hidden_root / "evaluator_config.json")
            expected = (bundle.hidden_root / "expected_output.json").read_text(encoding="utf-8")
            entrypoint = bundle.visible_root / config["entrypoint"]
            entrypoint.write_text(
                "from pathlib import Path\n"
                f"output = Path({config['required_output_path']!r})\n"
                "output.parent.mkdir(parents=True, exist_ok=True)\n"
                "whitespace = ' ' if output.exists() else ''\n"
                f"output.write_text({expected!r} + whitespace, encoding='utf-8')\n",
                encoding="utf-8",
            )
            evaluator = get_evaluator(bundle.manifest.family, bundle.manifest.evaluator_entrypoint)
            (bundle.visible_root / config["required_output_path"]).unlink(missing_ok=True)
            result = evaluator.evaluate(bundle.visible_root, bundle.manifest, bundle.hidden_root)

        self.assertFalse(result.success)
        self.assertEqual(result.subscores["exact_match"], 1.0)
        self.assertEqual(result.subscores["deterministic_rerun"], 0.0)
        self.assertGreater(result.score, 0.0)
        self.assertLess(result.score, 1.0)
