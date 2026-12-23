"""Shared dataset construction, feature definitions, and reliability checks for ML stages."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import ProjectConfig
from src.io_checks import validate_processed_dataset

RANDOM_STATE = 42
QUANTILE = 0.75
HORIZON_YEARS = 2
MODEL_WINDOW_START = 2004
MODEL_WINDOW_END = 2011
CB_FUNDING_MAX_YEAR = 2013
QUANTILE_SPLIT_FRACTION = 0.7
LOGGER_NAME = "defense_tech_investment"

ACTIVE_CB_REGIONS: tuple[str, ...] = ("Americas", "Asia", "Europe", "Middle East")

# Catch-all category filled by single generic keywords ("navy", "combat", "military"),
# so it contains unrelated companies (e.g. Gap, Jawbone).
EXCLUDED_TECHNOLOGIES: tuple[str, ...] = ("Other Defense Tech",)

MACRO_MEDIAN_COLS: tuple[str, ...] = (
    "military_spending",
    "military_spending_growth",
    "defense_gdp_ratio",
    "gdp_per_capita",
    "gdp_growth_pct",
    "rd_pct_gdp",
    "rd_expenditure_eur_m",
)

ECO_SUM_COLS: tuple[str, ...] = (
    "ecosystem_startup_count",
    "ecosystem_funding_usd",
)

TECH_SUM_COLS: tuple[str, ...] = (
    "cb_startup_count",
    "cb_funding_rounds",
    "cb_total_funding",
    "cb_startup_count_lag1",
    "cb_total_funding_lag1",
)

BASE_NUMERIC_COLS: tuple[str, ...] = (
    "cb_startup_count",
    "cb_funding_rounds",
    "cb_total_funding",
    "cb_startup_count_lag1",
    "cb_total_funding_lag1",
    "ecosystem_startup_count",
    "ecosystem_funding_usd",
    "military_spending",
    "military_spending_growth",
    "defense_gdp_ratio",
    "gdp_per_capita",
    "gdp_growth_pct",
    "rd_pct_gdp",
    "rd_expenditure_eur_m",
)

BASE_MISSING_COLS: tuple[str, ...] = (
    "cb_startup_count_missing",
    "cb_funding_rounds_missing",
    "cb_total_funding_missing",
    "cb_startup_count_lag1_missing",
    "cb_total_funding_lag1_missing",
)

CATEGORICAL_COLS: tuple[str, ...] = ("region", "technology")

RELIABILITY_THRESHOLDS = {
    "min_labeled": 80,
    "min_class_train": 15,
    "min_test": 20,
}

MODEL_NAMES = ("dummy", "decision_tree", "gaussian_nb", "mlp")


@dataclass
class ReliabilityResult:
    reliable: bool
    failed_conditions: list[str] = field(default_factory=list)
    n_labeled: int = 0
    n_train: int = 0
    n_test: int = 0
    train_class_counts: dict[str, int] = field(default_factory=dict)
    test_class_counts: dict[str, int] = field(default_factory=dict)


@dataclass
class SplitInfo:
    train_years: list[int]
    test_years: list[int]
    split_possible: bool
    split_warning: str | None = None


def report_path(config: ProjectConfig) -> Path:
    return config.project_root / "outputs" / "wyniki_modeli.md"


def experiment_config_path(config: ProjectConfig) -> Path:
    return config.outputs_models / "experiment_config.json"


def metrics_path(config: ProjectConfig) -> Path:
    return config.outputs_models / "metrics.json"


def _filter_regions(frame: pd.DataFrame) -> pd.DataFrame:
    region = frame["region"]
    mask = region.notna() & (region.astype(str).str.strip() != "")
    return frame.loc[mask].copy()


def build_region_technology_year_panel(
    frame: pd.DataFrame,
    *,
    year_min: int | None = None,
    year_max: int | None = None,
) -> pd.DataFrame:
    """
    Aggregate country×technology×year panel cleanly to region×technology×year:
      - Macro/defense/R&D indicators: median across deduplicated country×year within region×year.
      - Ecosystem indicators: sum (min_count=1) across deduplicated country×year within region×year.
      - Tech-specific Crunchbase counts/funding: sum (min_count=1) across countries within region×tech×year.
    """
    df = _filter_regions(frame)
    if year_min is not None:
        df = df[df["year"] >= year_min]
    if year_max is not None:
        df = df[df["year"] <= year_max]

    cy = df.drop_duplicates(subset=["country_iso3", "year"]).copy()
    ry_med = cy.groupby(["region", "year"], as_index=False)[list(MACRO_MEDIAN_COLS)].median()
    ry_eco = cy.groupby(["region", "year"], as_index=False)[list(ECO_SUM_COLS)].sum(min_count=1)

    rty_tech = df.groupby(["region", "technology", "year"], as_index=False)[list(TECH_SUM_COLS)].sum(min_count=1)

    panel = (
        rty_tech.merge(ry_med, on=["region", "year"], how="left")
        .merge(ry_eco, on=["region", "year"], how="left")
        .sort_values(["region", "technology", "year"])
        .reset_index(drop=True)
    )
    for col in BASE_NUMERIC_COLS:
        panel[f"{col}_missing"] = panel[col].isna().astype(int)
    # No Crunchbase record in a given year means zero companies/rounds, not an unknown value.
    panel[list(TECH_SUM_COLS)] = panel[list(TECH_SUM_COLS)].fillna(0.0)
    return panel


def _chronological_split(years: pd.Series) -> SplitInfo:
    unique = sorted(int(y) for y in years.dropna().unique())
    if len(unique) < 2:
        return SplitInfo(
            train_years=unique,
            test_years=[],
            split_possible=False,
            split_warning="Mniej niż dwa różne lata z etykietami — brak sensownego podziału chronologicznego.",
        )
    n_train_years = max(1, min(len(unique) - 1, int(np.floor(QUANTILE_SPLIT_FRACTION * len(unique)))))
    return SplitInfo(
        train_years=unique[:n_train_years],
        test_years=unique[n_train_years:],
        split_possible=True,
        split_warning=None,
    )


def _build_labeled_panel(frame: pd.DataFrame) -> pd.DataFrame:
    """
    Build labeled Region × Technology × Year rows on the coherent global Crunchbase window
    (origin t in 2004..2011; 24-month target = cb_total_funding in t+1 + t+2, within 2005..2013).
    Only active Crunchbase macro-regions (Americas, Asia, Europe, Middle East) are included.
    Inside an active Crunchbase region-year, missing tech-level funding represents 0 disclosed rounds.
    """
    panel = build_region_technology_year_panel(frame, year_min=MODEL_WINDOW_START, year_max=CB_FUNDING_MAX_YEAR)
    panel = panel[panel["region"].isin(ACTIVE_CB_REGIONS)].copy()

    # Confirmed Crunchbase region-years with observed disclosed defense rounds
    active_ry = set(
        zip(
            panel.loc[panel["cb_total_funding"] > 0, "region"],
            panel.loc[panel["cb_total_funding"] > 0, "year"],
            strict=True,
        )
    )

    idx = panel.set_index(["region", "technology", "year"])
    labeled_rows: list[dict[str, Any]] = []

    for _, prow in panel.iterrows():
        reg = str(prow["region"])
        tech = str(prow["technology"])
        year_t = int(prow["year"])
        if not (MODEL_WINDOW_START <= year_t <= MODEL_WINDOW_END):
            continue
        if (reg, year_t + 1) not in active_ry or (reg, year_t + 2) not in active_ry:
            continue

        f1 = idx.loc[(reg, tech, year_t + 1), "cb_total_funding"] if (reg, tech, year_t + 1) in idx.index else np.nan
        f2 = idx.loc[(reg, tech, year_t + 2), "cb_total_funding"] if (reg, tech, year_t + 2) in idx.index else np.nan
        future_funding = float(0.0 if pd.isna(f1) else f1) + float(0.0 if pd.isna(f2) else f2)

        row_dict = prow.to_dict()
        row_dict["future_funding"] = future_funding
        labeled_rows.append(row_dict)

    if not labeled_rows:
        return pd.DataFrame()
    return pd.DataFrame(labeled_rows).sort_values(["year", "region", "technology"]).reset_index(drop=True)


def feature_columns() -> tuple[list[str], list[str], list[str]]:
    """Return (cat_cols, num_cols, miss_cols) used by every model."""
    return list(CATEGORICAL_COLS), list(BASE_NUMERIC_COLS), list(BASE_MISSING_COLS)


def assess_reliability(
    labeled: pd.DataFrame,
    train_mask: pd.Series,
    test_mask: pd.Series,
    *,
    split: SplitInfo,
) -> ReliabilityResult:
    failed: list[str] = []
    n_labeled = int(len(labeled))
    n_train = int(train_mask.sum())
    n_test = int(test_mask.sum())

    if not split.split_possible:
        failed.append(split.split_warning or "Nie udało się utworzyć podziału train/test.")
    if n_labeled < RELIABILITY_THRESHOLDS["min_labeled"]:
        failed.append(f"n_labeled ({n_labeled}) < {RELIABILITY_THRESHOLDS['min_labeled']}")
    if n_test < RELIABILITY_THRESHOLDS["min_test"]:
        failed.append(f"n_test ({n_test}) < {RELIABILITY_THRESHOLDS['min_test']}")

    train_y = labeled.loc[train_mask, "target_high_funding"] if n_train else pd.Series(dtype=int)
    test_y = labeled.loc[test_mask, "target_high_funding"] if n_test else pd.Series(dtype=int)

    train_counts = train_y.value_counts().sort_index().astype(int).to_dict() if len(train_y) else {}
    test_counts = test_y.value_counts().sort_index().astype(int).to_dict() if len(test_y) else {}
    train_counts_str = {str(int(k)): int(v) for k, v in train_counts.items()}
    test_counts_str = {str(int(k)): int(v) for k, v in test_counts.items()}

    min_class = RELIABILITY_THRESHOLDS["min_class_train"]
    for label in (0, 1):
        count = train_counts.get(label, 0)
        if count < min_class:
            failed.append(f"klasa {label} w zbiorze treningowym ({count}) < {min_class}")
    if set(train_counts.keys()) != {0, 1}:
        failed.append(f"zbiór treningowy nie zawiera obu klas (obecne: {sorted(train_counts.keys())})")
    if set(test_counts.keys()) != {0, 1}:
        failed.append(f"zbiór testowy nie zawiera obu klas (obecne: {sorted(test_counts.keys())})")
    if n_train == 0 or n_test == 0:
        failed.append("pusty zbiór treningowy lub testowy po podziale chronologicznym")

    return ReliabilityResult(
        reliable=len(failed) == 0,
        failed_conditions=failed,
        n_labeled=n_labeled,
        n_train=n_train,
        n_test=n_test,
        train_class_counts=train_counts_str,
        test_class_counts=test_counts_str,
    )


def prepare_labeled_dataset(
    config: ProjectConfig,
) -> tuple[pd.DataFrame, SplitInfo, ReliabilityResult, float | None]:
    """Build labeled region×technology×year table and assign chronological split + train-only threshold."""
    np.random.seed(RANDOM_STATE)
    raw = validate_processed_dataset(config)
    labeled = _build_labeled_panel(raw)
    if len(labeled):
        labeled = labeled[~labeled["technology"].isin(EXCLUDED_TECHNOLOGIES)].reset_index(drop=True)
    split = _chronological_split(labeled["year"] if len(labeled) else pd.Series(dtype=int))

    train_mask = labeled["year"].isin(split.train_years) if len(labeled) else pd.Series(dtype=bool)
    test_mask = labeled["year"].isin(split.test_years) if len(labeled) else pd.Series(dtype=bool)

    threshold: float | None = None
    if len(labeled) and train_mask.any():
        train_ff = labeled.loc[train_mask, "future_funding"]
        threshold = float(train_ff.quantile(QUANTILE))
        labeled = labeled.copy()
        labeled["target_high_funding"] = (labeled["future_funding"] > threshold).astype(int)
    elif len(labeled):
        labeled = labeled.copy()
        labeled["target_high_funding"] = np.nan

    reliability = assess_reliability(labeled, train_mask, test_mask, split=split)
    labeled["_train_mask"] = train_mask
    labeled["_test_mask"] = test_mask
    return labeled, split, reliability, threshold


def build_warning_message(reliability: ReliabilityResult, split: SplitInfo, threshold: float | None) -> str:
    parts = [
        "OSTRZEŻENIE: eksperyment uznany za niestabilny — modele nie zostały wytrenowane.",
        f"Liczba wierszy z etykietą: n_labeled={reliability.n_labeled}.",
        f"Podział chronologiczny: train={split.train_years}, test={split.test_years}; "
        f"n_train={reliability.n_train}, n_test={reliability.n_test}.",
    ]
    if threshold is not None:
        parts.append(f"Próg kwantylowy {QUANTILE} (tylko train): {threshold:.6g} USD.")
    if reliability.failed_conditions:
        parts.append("Niespełnione warunki: " + "; ".join(reliability.failed_conditions) + ".")
    return " ".join(parts)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

