"""Orchestrate pipeline stages with logging and fail-fast data checks."""

from __future__ import annotations

import logging
from collections.abc import Callable
from enum import Enum

from src.clean_data import clean_raw_tables
from src.config import ProjectConfig
from src.download_data import run_download, verify_raw_sources
from src.merge_data import merge_cleaned_tables
from src.statistical_analysis import run_statistical_analysis
from src.train_models import train_models

logger = logging.getLogger("defense_tech_investment")


class PipelineStep(str, Enum):
    DOWNLOAD = "download"
    VERIFY = "verify"
    CLEAN = "clean"
    MERGE = "merge"
    STATS = "stats"
    TRAIN = "train"
    ALL = "all"


def ensure_output_dirs(config: ProjectConfig) -> None:
    for directory in (
        config.outputs_charts,
        config.outputs_models,
        config.logging.file.parent,
        config.final_dataset.parent,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def _log_stage_begin(label: str) -> None:
    logger.info("=== Początek etapu: %s ===", label)


def _log_stage_end(label: str) -> None:
    logger.info("=== Koniec etapu: %s ===", label)


def _run_labeled_stage(label: str, fn: Callable[[], object]) -> None:
    _log_stage_begin(label)
    fn()
    _log_stage_end(label)


def run_full_sequence(config: ProjectConfig) -> None:
    """Run all pipeline stages in order (same as ``--all`` / ``--step all``)."""
    logger.info("=== Pełny przebieg pipeline (4 etapy) ===")
    ensure_output_dirs(config)

    _run_labeled_stage("Pobranie i kontrola źródeł", lambda: run_download(config))
    _run_labeled_stage(
        "Czyszczenie i integracja danych",
        lambda: merge_cleaned_tables(config, clean_raw_tables(config)),
    )
    _run_labeled_stage("Analiza eksploracyjna (EDA)", lambda: run_statistical_analysis(config))
    _run_labeled_stage("Trening i ocena modeli", lambda: train_models(config))

    logger.info("=== Pełny przebieg pipeline zakończony powodzeniem ===")


def run_step(config: ProjectConfig, step: PipelineStep) -> None:
    ensure_output_dirs(config)

    if step == PipelineStep.DOWNLOAD:
        run_download(config)
        return

    if step == PipelineStep.VERIFY:
        verify_raw_sources(config)
        return

    if step == PipelineStep.CLEAN:
        clean_raw_tables(config)
        return

    if step == PipelineStep.MERGE:
        merge_cleaned_tables(config)
        return

    if step == PipelineStep.STATS:
        run_statistical_analysis(config)
        return

    if step == PipelineStep.TRAIN:
        train_models(config)
        return

    if step == PipelineStep.ALL:
        run_full_sequence(config)
        return

    raise ValueError(f"Nieznany krok pipeline: {step}")


def run_eda(config: ProjectConfig) -> None:
    ensure_output_dirs(config)
    run_statistical_analysis(config)


def run_train_only(config: ProjectConfig) -> None:
    ensure_output_dirs(config)
    train_models(config)
