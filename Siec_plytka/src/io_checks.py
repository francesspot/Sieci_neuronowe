"""Validation helpers for required data files."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import ProjectConfig
from src.exceptions import MissingDataError


def _issue_missing_path(path: Path, explanation: str) -> str:
    return f"{path}: {explanation}"


def check_path_exists_non_empty(path: Path, label: str, origin_hint: str) -> str | None:
    """Return an issue string if the path is missing or empty; otherwise None."""
    if not path.exists():
        return _issue_missing_path(
            path,
            f"plik nie istnieje ({label}). Uzupełnij prawdziwe dane. Źródło: {origin_hint}",
        )
    if path.is_file() and path.stat().st_size == 0:
        return _issue_missing_path(
            path,
            f"plik jest pusty ({label}). Wymagany nagłówek CSV i co najmniej jeden wiersz danych. "
            f"Źródło: {origin_hint}",
        )
    return None


def check_csv_has_data(
    path: Path,
    label: str,
    origin_hint: str,
    expected_columns: tuple[str, ...] | None = None,
) -> str | None:
    """Validate CSV: exists, non-empty, header, at least one data row."""
    base = check_path_exists_non_empty(path, label, origin_hint)
    if base:
        return base
    try:
        frame = pd.read_csv(path)
    except Exception as exc:  # noqa: BLE001 — report readable pipeline error
        return _issue_missing_path(
            path,
            f"nie można odczytać CSV ({label}): {exc}. Źródło: {origin_hint}",
        )
    if frame.shape[0] < 1:
        return _issue_missing_path(
            path,
            f"brak wierszy danych ({label}) — tylko nagłówek lub pusty plik. "
            f"Dostarcz prawdziwe rekordy; nie generuj sztucznych wartości. Źródło: {origin_hint}",
        )
    if expected_columns:
        missing_cols = [c for c in expected_columns if c not in frame.columns]
        if missing_cols:
            return _issue_missing_path(
                path,
                f"brakuje kolumn {missing_cols} (oczekiwane: {list(expected_columns)}). Źródło: {origin_hint}",
            )
    return None


def collect_raw_source_issues(config: ProjectConfig) -> list[str]:
    """Check all real configured acquisition sources (including extracted CSVs)."""
    issues: list[str] = []
    for source in config.acquisition.sources:
        target = (config.project_root / source.local_path).resolve()
        origin = source.source_url or source.source_page or source.dataset_version
        issue = check_path_exists_non_empty(target, source.id, origin)
        if issue:
            issues.append(issue)
            continue
        if source.extract_dir and source.expected_csv_name:
            csv_path = (config.project_root / source.extract_dir / source.expected_csv_name).resolve()
            csv_issue = check_path_exists_non_empty(csv_path, f"{source.id}:{source.expected_csv_name}", origin)
            if csv_issue:
                issues.append(csv_issue)
                continue
        elif target.suffix.lower() == ".csv":
            csv_issue = check_csv_has_data(
                target,
                source.id,
                origin,
                source.required_columns if source.required_columns else None,
            )
            if csv_issue:
                issues.append(csv_issue)
    return issues


def raise_if_issues(issues: list[str]) -> None:
    if issues:
        raise MissingDataError(issues)


def validate_processed_dataset(config: ProjectConfig) -> pd.DataFrame:
    """Ensure final processed CSV exists and has data rows."""
    path = config.final_dataset
    origin = (
        "Wynik etapu merge na podstawie oczyszczonych tabel surowych; "
        "nie wolno wypełniać pliku fikcyjnymi wierszami."
    )
    issue = check_csv_has_data(path, "final_dataset", origin)
    raise_if_issues([issue] if issue else [])
    return pd.read_csv(path)