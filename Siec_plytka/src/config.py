"""Load and resolve project configuration from config.yaml."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class LoggingConfig:
    level: str
    file: Path


@dataclass(frozen=True)
class AcquisitionSourceConfig:
    id: str
    mode: str
    dataset_version: str
    source_url: str
    source_page: str
    license: str
    local_path: str
    required_columns: tuple[str, ...] = ()
    required_column_groups: dict[str, tuple[str, ...]] | None = None
    optional_zip_path: str | None = None
    extract_dir: str | None = None
    expected_csv_name: str | None = None
    doi: str | None = None
    codebook_url: str | None = None
    version_note: str | None = None


@dataclass(frozen=True)
class AcquisitionConfig:
    metadata_path: Path
    report_path: Path
    user_agent: str
    sources: tuple[AcquisitionSourceConfig, ...]


@dataclass(frozen=True)
class ProjectConfig:
    name: str
    project_root: Path
    acquisition: AcquisitionConfig
    final_dataset: Path
    outputs_charts: Path
    outputs_models: Path
    logging: LoggingConfig

    def cleaned_path(self, key: str) -> Path:
        return (self.project_root / "data" / "processed" / f"{key}_clean.csv").resolve()


def _require_mapping(data: Any, key: str) -> dict[str, Any]:
    block = data.get(key)
    if not isinstance(block, dict):
        raise ValueError(f"config.yaml: sekcja '{key}' musi być mapą.")
    return block


def load_config(config_path: Path | None = None) -> ProjectConfig:
    """Load config.yaml; paths are resolved relative to the project root (parent of config file)."""
    if config_path is None:
        config_path = Path(__file__).resolve().parent.parent / "config.yaml"
    config_path = config_path.resolve()
    project_root = config_path.parent

    with config_path.open(encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle) or {}

    project = _require_mapping(raw, "project")
    paths = _require_mapping(raw, "paths")
    logging_block = _require_mapping(raw, "logging")

    name = str(project.get("name", "Defense Tech Investment Intelligence"))

    def resolve(rel: str) -> Path:
        return (project_root / rel).resolve()

    paths_files = _require_mapping(paths, "files")
    paths_outputs = _require_mapping(paths, "outputs")

    acquisition = _load_acquisition_config(raw, project_root, resolve)

    return ProjectConfig(
        name=name,
        project_root=project_root,
        acquisition=acquisition,
        final_dataset=resolve(str(paths_files["final_dataset"])),
        outputs_charts=resolve(str(paths_outputs["charts"])),
        outputs_models=resolve(str(paths_outputs["models"])),
        logging=LoggingConfig(
            level=str(logging_block.get("level", "INFO")),
            file=resolve(str(logging_block.get("file", "outputs/pipeline.log"))),
        ),
    )


def _load_acquisition_config(
    raw: dict[str, Any],
    project_root: Path,
    resolve: Any,
) -> AcquisitionConfig:
    block = raw.get("acquisition")
    if not isinstance(block, dict):
        raise ValueError("config.yaml: brak wymaganej sekcji 'acquisition'.")
    metadata_rel = block.get("metadata_path")
    report_rel = block.get("report_path")
    user_agent = block.get("user_agent")
    if not metadata_rel or not report_rel or not user_agent:
        raise ValueError(
            "config.yaml: acquisition wymaga pól metadata_path, report_path i user_agent."
        )
    sources_block = block.get("sources")
    if not isinstance(sources_block, dict) or not sources_block:
        raise ValueError("config.yaml: acquisition.sources musi być niepustą mapą.")

    sources: list[AcquisitionSourceConfig] = []
    for source_id, spec in sources_block.items():
        if not isinstance(spec, dict):
            raise ValueError(f"acquisition.sources.{source_id}: musi być mapą.")
        mode = str(spec.get("mode", ""))
        if mode not in ("manual", "automatic"):
            raise ValueError(f"acquisition.sources.{source_id}: mode musi być 'manual' lub 'automatic'.")
        local_path = spec.get("local_path")
        source_page = spec.get("source_page", "")
        if not local_path:
            raise ValueError(f"acquisition.sources.{source_id}: brak pola 'local_path'.")
        if mode == "automatic" and not spec.get("source_url"):
            raise ValueError(f"acquisition.sources.{source_id}: automatic wymaga 'source_url'.")
        req_cols_raw = spec.get("required_columns", [])
        if not isinstance(req_cols_raw, list):
            raise ValueError(f"acquisition.sources.{source_id}: required_columns musi być listą.")
        groups_raw = spec.get("required_column_groups")
        groups: dict[str, tuple[str, ...]] | None = None
        if groups_raw is not None:
            if not isinstance(groups_raw, dict):
                raise ValueError(
                    f"acquisition.sources.{source_id}: required_column_groups musi być mapą."
                )
            groups = {
                str(k): tuple(str(c) for c in v)
                for k, v in groups_raw.items()
                if isinstance(v, list)
            }
        sources.append(
            AcquisitionSourceConfig(
                id=source_id,
                mode=mode,
                dataset_version=str(spec.get("dataset_version", "")),
                source_url=str(spec.get("source_url", "")),
                source_page=str(source_page),
                license=str(spec.get("license", "")),
                local_path=str(local_path),
                required_columns=tuple(str(c) for c in req_cols_raw),
                required_column_groups=groups,
                optional_zip_path=(
                    str(spec["optional_zip_path"]) if spec.get("optional_zip_path") else None
                ),
                extract_dir=str(spec["extract_dir"]) if spec.get("extract_dir") else None,
                expected_csv_name=(
                    str(spec["expected_csv_name"]) if spec.get("expected_csv_name") else None
                ),
                doi=str(spec["doi"]) if spec.get("doi") else None,
                codebook_url=str(spec["codebook_url"]) if spec.get("codebook_url") else None,
                version_note=str(spec["version_note"]) if spec.get("version_note") else None,
            )
        )

    return AcquisitionConfig(
        metadata_path=resolve(str(metadata_rel)),
        report_path=resolve(str(report_rel)),
        user_agent=str(user_agent),
        sources=tuple(sources),
    )