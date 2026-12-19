from __future__ import annotations

import json
import os
import re
import shutil
from collections.abc import Iterable, Iterator
from pathlib import Path
from tempfile import TemporaryDirectory

from synthetic_workspace_gym.generators.registry import get_generator
from synthetic_workspace_gym.runtime.environment import (
    LoadedEnvironment,
    load_environment,
)
from synthetic_workspace_gym.schemas import EnvironmentManifest
from synthetic_workspace_gym.utils.io import read_json, write_json
from synthetic_workspace_gym.utils.paths import ensure_within_root

_WORKSPACE = "/workspace"
_BASE_IMAGE = "python:3.12-slim"
_AGENT_DOCKERFILE = f"""\
FROM {_BASE_IMAGE}
ENV PYTHONDONTWRITEBYTECODE=1
WORKDIR {_WORKSPACE}
COPY workspace/ {_WORKSPACE}/
"""
_VERIFIER_DOCKERFILE = f"""\
FROM {_BASE_IMAGE}
ENV PYTHONDONTWRITEBYTECODE=1
RUN useradd --create-home swg && mkdir -p {_WORKSPACE}
COPY . /tests/
RUN chmod -R a+rX,go-w /tests && chmod 755 /tests/test.sh
WORKDIR /tests
"""
_TEST_SCRIPT = f"""\
#!/bin/bash
set -euo pipefail
mkdir -p /logs/verifier
chmod 0755 /logs/verifier
chown -hR swg:swg {_WORKSPACE}
reward=$(runuser -u swg -- python /tests/verify.py {_WORKSPACE})
printf '%s\\n' "$reward" > /logs/verifier/reward.txt
"""
_SOLVE_SCRIPT = f"""\
#!/bin/bash
set -euo pipefail
cp -R /solution/files/. {_WORKSPACE}/
"""


def generate_environments(
    rows: Iterable[dict[str, object]],
) -> Iterator[LoadedEnvironment]:
    for row in rows:
        generator = get_generator(str(row["family"]))
        spec = generator.sample_spec(
            difficulty=int(row["difficulty"]),
            seed=int(row["seed"]),
            scenario_id=row.get("scenario"),
            split=row.get("split"),
            task_id=row.get("task_id"),
        )
        with TemporaryDirectory(prefix="swg-harbor-source-") as temporary:
            # Harbor's Oracle can validate the reference in Linux after export.
            bundle = generator.generate_instance(spec, Path(temporary), validate=False)
            yield load_environment(bundle.root)


def existing_environments(root: Path) -> Iterator[LoadedEnvironment]:
    if not root.is_dir():
        raise FileNotFoundError(f"SWG environment directory does not exist: {root}")
    if (root / "manifest.json").is_file():
        yield load_environment(root)
        return
    if (root / "environments").is_dir():
        root = root / "environments"  # Prime export root
    for directory, subdirectories, _ in os.walk(root):
        environment_root = Path(directory)
        if (environment_root / "manifest.json").is_file():
            subdirectories.clear()
            yield load_environment(environment_root)
        else:
            subdirectories.sort(key=Path)


def export_dataset(
    output: Path,
    environments: Iterable[LoadedEnvironment],
    *,
    include_solution: bool = True,
) -> int:
    """Write a flat Harbor dataset. Publish the directory after every task is ready."""
    output = output.absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Harbor output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".swg-harbor-", dir=output.parent) as temporary:
        tasks = Path(temporary) / "tasks"
        tasks.mkdir()
        count = 0
        for environment in environments:
            _write_task(tasks, environment, include_solution=include_solution)
            count += 1
        if not count:
            raise ValueError("No SWG environments matched the Harbor export")
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Harbor output already exists: {output}")
        tasks.rename(output)
    return count


def _write_task(
    tasks: Path, environment: LoadedEnvironment, *, include_solution: bool
) -> None:
    manifest = environment.manifest
    branch_path = environment.root / "branch.json"
    branch = read_json(branch_path) if branch_path.is_file() else {}
    name = branch.get("task_id", manifest.env_id)
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name):
        raise ValueError(f"Invalid SWG environment ID for Harbor: {name!r}")
    task = tasks / name
    if task.exists():
        raise ValueError(f"Duplicate SWG environment ID in Harbor export: {name}")

    visible, hidden = (
        _check_source_tree(environment.root, relative)
        for relative in (manifest.workspace_root, manifest.hidden_root)
    )
    if visible == hidden or visible in hidden.parents or hidden in visible.parents:
        raise ValueError(f"Visible and hidden trees overlap for {name}")

    agent = task / "environment"
    tests = task / "tests"
    shutil.copytree(visible, agent / "workspace")
    shutil.copytree(hidden, tests / "hidden")
    _write_text(agent / "Dockerfile", _AGENT_DOCKERFILE)
    _write_text(tests / "Dockerfile", _VERIFIER_DOCKERFILE)
    _write_text(tests / "test.sh", _TEST_SCRIPT, executable=True)
    shutil.copyfile(Path(__file__).with_name("verify.py"), tests / "verify.py")
    _copy_evaluator(tests)

    verifier_manifest = manifest.to_dict()
    verifier_manifest.pop("reference_solution")
    write_json(tests / "manifest.json", verifier_manifest)
    _write_text(task / "instruction.md", _instruction(manifest))
    _write_text(task / "task.toml", _task_config(manifest, branch))

    files = manifest.reference_solution.get("files", {})
    if include_solution and files:
        solution = task / "solution"
        solution_files = solution / "files"
        for relative, content in files.items():
            target = ensure_within_root(solution_files, relative)
            _write_text(target, str(content))
        _write_text(solution / "solve.sh", _SOLVE_SCRIPT, executable=True)


def _copy_evaluator(tests: Path) -> None:
    package = Path(__file__).resolve().parents[1]
    target = tests / package.name
    # The grader only needs these stdlib-only modules, without the hub entrypoint.
    _write_text(target / "__init__.py", "")
    for module in ("evaluators", "schemas", "utils"):
        for path in (package / module).rglob("*.py"):
            destination = target / path.relative_to(package)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, destination)


def _check_source_tree(root: Path, relative: str) -> Path:
    tree = ensure_within_root(root, relative)
    if tree == root or tree != root.joinpath(relative).absolute() or not tree.is_dir():
        raise ValueError(
            f"Expected a separate workspace directory under {root}: {relative!r}"
        )
    for path in tree.rglob("*"):
        if (
            path.is_symlink()
            or path.resolve() != path
            or not (path.is_file() or path.is_dir())
        ):
            raise ValueError(f"Unsupported workspace entry in Harbor export: {path}")
    return tree


def _instruction(manifest: EnvironmentManifest) -> str:
    descriptor = manifest.metadata.get("task_descriptor", {})
    lines = [
        manifest.instruction.rstrip(),
        "",
        f"Work in `{_WORKSPACE}` and leave your final changes there.",
    ]
    for key in ("required_output_path", "output_path", "target_path"):
        if descriptor.get(key):
            lines.append(f"Required final artifact is `{descriptor[key]}`.")
            break
    if descriptor.get("entrypoint"):
        lines.append(f"The workspace entrypoint is `{descriptor['entrypoint']}`.")
    return "\n".join(lines) + "\n"


def _task_config(manifest: EnvironmentManifest, branch: dict) -> str:
    provenance = manifest.metadata.get("release_provenance", {})
    metadata = {
        "env_id": manifest.env_id,
        "family": manifest.family.value,
        "difficulty": manifest.difficulty,
        "seed": manifest.seed,
        "scenario": manifest.metadata.get("scenario_id")
        or manifest.metadata.get("scenario"),
        "split": manifest.metadata.get("split"),
        "task_id": branch.get("task_id", manifest.metadata.get("task_id")),
        "generation_fingerprint": provenance.get("generation_fingerprint"),
        "environment_version": provenance.get("environment_version"),
        "evaluator_version": provenance.get("evaluator_version"),
    }
    metadata_toml = "\n".join(
        f"{key} = {json.dumps(value, ensure_ascii=False)}"
        for key, value in metadata.items()
        if value is not None
    )
    agent_timeout = branch.get("time_limit_seconds", manifest.time_limit_seconds)
    return f"""\
version = "1.0"
artifacts = ["{_WORKSPACE}"]

[metadata]
{metadata_toml}

[agent]
timeout_sec = {float(agent_timeout)}

[environment]
cpus = 2
memory_mb = 4096
storage_mb = 4096

[verifier]
environment_mode = "separate"
timeout_sec = {max(180, manifest.time_limit_seconds * 4)}.0

[verifier.environment]
network_mode = "no-network"
cpus = 2
memory_mb = 4096
storage_mb = 4096
"""


def _write_text(path: Path, content: str, *, executable: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8", newline="\n")
    if executable:
        path.chmod(0o755)
