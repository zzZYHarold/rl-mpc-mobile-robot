"""Dependency-light immutable archive helpers.

These helpers deliberately avoid importing training, plotting, ROS, or CAN
modules so hardware qualification runners can validate evidence in a minimal
field environment.
"""
from __future__ import annotations

import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any, Iterable, Sequence

import yaml


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def timestamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def get_git_commit(root: str | Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, check=True,
            capture_output=True, text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def write_csv(
    path: str | Path,
    rows: Sequence[dict[str, object]],
    fieldnames: Sequence[str] | None = None,
) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    names = list(fieldnames or (list(rows[0]) if rows else ()))
    if not names:
        raise ValueError(f"empty CSV schema: {output}")
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=names, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return output


def write_json(path: str | Path, data: object) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return output


def snapshot_configs(destination: str | Path, configs: dict[str, object]) -> Path:
    output = Path(destination) / "config_snapshot"
    output.mkdir(parents=True, exist_ok=True)
    for name, data in configs.items():
        filename = name if name.endswith(".yaml") else f"{name}.yaml"
        with (output / filename).open("w", encoding="utf-8") as handle:
            yaml.safe_dump(data, handle, sort_keys=False, allow_unicode=True)
    return output


def workspace_fingerprint(root: str | Path) -> dict[str, object]:
    base = Path(root)
    paths: list[Path] = []
    for relative in ("rl_mpc", "scripts", "configs", "tests", "assets", "ros1"):
        folder = base / relative
        if folder.is_dir():
            paths.extend(path for path in folder.rglob("*") if path.is_file())
    for relative in ("requirements.txt", "AGENTS.md"):
        path = base / relative
        if path.is_file():
            paths.append(path)
    records = []
    for path in sorted(set(paths)):
        if any(
            part in {"__pycache__", ".pytest_cache", ".mypy_cache"}
            for part in path.parts
        ):
            continue
        if path.suffix == ".pyc":
            continue
        records.append({
            "path": path.relative_to(base).as_posix(),
            "sha256": sha256_file(path),
        })
    encoded = json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
    return {"sha256": hashlib.sha256(encoded).hexdigest(), "files": records}


def artifact_records(
    paths: Iterable[str | Path], root: str | Path,
) -> list[dict[str, object]]:
    base = Path(root)
    output = []
    for path in sorted(Path(item) for item in paths):
        output.append({
            "path": path.relative_to(base).as_posix(),
            "size": path.stat().st_size,
            "sha256": sha256_file(path),
        })
    return output


def _inside(root: Path, relative: object, label: str) -> Path:
    candidate = (root / str(relative)).resolve()
    if root != candidate and root not in candidate.parents:
        raise ValueError(f"{label} escapes archive")
    return candidate


def validated_manifest(
    path: Path, expected_hash: str, expected_artifacts: int, phase: str,
) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"{phase} manifest missing: {path}")
    actual_hash = sha256_file(path)
    if actual_hash != expected_hash:
        raise ValueError(f"{phase} manifest hash mismatch")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise ValueError(f"{phase} archive incomplete")
    records = manifest.get("archived_artifacts", [])
    if len(records) != expected_artifacts:
        raise ValueError(f"{phase} artifact count mismatch")
    root = path.parent.resolve()
    for record in records:
        artifact = _inside(root, record["path"], f"{phase} artifact")
        if (
            not artifact.is_file()
            or artifact.stat().st_size != int(record["size"])
            or sha256_file(artifact) != str(record["sha256"])
        ):
            raise ValueError(f"{phase} artifact drift: {record['path']}")
    return {
        "root": root,
        "manifest": manifest,
        "manifest_path": path.resolve(),
        "manifest_sha256": actual_hash,
        "artifacts_verified": len(records),
    }
