from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from synthetic_workspace_gym.generators.registry import get_generator
from synthetic_workspace_gym.harbor.export import existing_environments, export_dataset


class HarborCollectionTests(unittest.TestCase):
    def test_export_preserves_workspace_manifest_in_nested_collection(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            collection = root / "collection"
            generator = get_generator("tabular")
            bundle = generator.generate_instance(
                generator.sample_spec(difficulty=1, seed=42),
                collection / "group",
                validate=False,
            )
            relative = Path("config/manifest.json")
            workspace_manifest = bundle.visible_root / relative
            workspace_manifest.parent.mkdir(parents=True, exist_ok=True)
            content = b'{"version": 1}\n'
            workspace_manifest.write_bytes(content)

            dataset = root / "dataset"
            self.assertEqual(export_dataset(dataset, existing_environments(collection)), 1)
            exported_manifest = (
                dataset / bundle.manifest.env_id / "environment/workspace" / relative
            )
            self.assertEqual(exported_manifest.read_bytes(), content)
