"""Merge all 8 cleaned sources into country × technology × year panel without lag leakage."""

from __future__ import annotations

import base64
import io
import json
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import ProjectConfig
from src.country_iso import ISO3_TO_MACRO_REGION
from src.technology_map import TECHNOLOGY_CATEGORIES

logger = logging.getLogger("defense_tech_investment")

MACRO_LAG_COLS = [
    "conflict_events",
    "conflict_intensity",
    "conflict_trend",
    "military_spending",
    "military_spending_growth",
    "defense_gdp_ratio",
    "nato_milex_usd_m",
    "nato_defense_gdp_pct",
    "nato_equipment_share_pct",
    "gdp_usd",
    "gdp_per_capita",
    "gdp_growth_pct",
    "population",
    "rd_pct_gdp",
    "rd_expenditure_eur_m",
    "rd_growth",
    "ecosystem_startup_count",
    "ecosystem_funding_usd",
    "ecosystem_funding_rounds",
]

TECH_LAG_COLS = [
    "total_funding",
    "cb_total_funding",
    "funding_rounds",
    "cb_funding_rounds",
    "startup_count",
    "cb_startup_count",
    "yc_startup_count",
    "median_funding",
    "average_funding",
]

NUMERIC_FEATURES = MACRO_LAG_COLS + TECH_LAG_COLS


def _default_cleaned_paths(config: ProjectConfig) -> dict[str, Path]:
    root = config.project_root / "data" / "processed"
    return {
        "startups": (root / "startups_clean.csv").resolve(),
        "funding_rounds": (root / "funding_rounds_clean.csv").resolve(),
        "ecosystem": (root / "ecosystem_country_year.csv").resolve(),
        "conflicts": (root / "conflicts_country_year.csv").resolve(),
        "economy": (root / "economy_country_year.csv").resolve(),
    }


def _load_meta(config: ProjectConfig) -> dict:
    meta_path = (config.project_root / "data/processed/clean_quality_meta.json").resolve()
    if not meta_path.exists():
        return {}
    with meta_path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _country_year_index(
    conflicts: pd.DataFrame,
    economy: pd.DataFrame,
    startups: pd.DataFrame,
    funding_rounds: pd.DataFrame,
    ecosystem: pd.DataFrame,
) -> dict[str, set[int]]:
    idx: dict[str, set[int]] = {}
    for frame, ycol in (
        (conflicts, "year"),
        (economy, "year"),
        (ecosystem, "year"),
        (startups.dropna(subset=["founded_year"]), "founded_year"),
        (funding_rounds.dropna(subset=["round_year"]), "round_year"),
    ):
        if frame.empty or ycol not in frame.columns:
            continue
        pairs = frame[["country_iso3", ycol]].dropna().drop_duplicates()
        for iso, yr in zip(pairs["country_iso3"], pairs[ycol], strict=True):
            y_int = int(yr)
            if 1949 <= y_int <= 2026:
                idx.setdefault(str(iso), set()).add(y_int)
    return idx


def _build_scaffold(country_years: dict[str, set[int]]) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for iso, years in sorted(country_years.items()):
        for year in sorted(years):
            for tech in TECHNOLOGY_CATEGORIES:
                records.append({"country_iso3": iso, "technology": tech, "year": int(year)})
    return pd.DataFrame(records)


def _attach_startup_and_funding_columns(
    panel: pd.DataFrame,
    startups: pd.DataFrame,
    funding_rounds: pd.DataFrame,
) -> pd.DataFrame:
    keys = ["country_iso3", "technology", "year"]

    # Startup founding counts (all + by source)
    founded = startups.dropna(subset=["founded_year"]).copy()
    founded["year"] = founded["founded_year"].astype(int)
    founded = founded[founded["year"].between(1949, 2026)]

    total_sc = founded.groupby(keys, as_index=False).size().rename(columns={"size": "startup_count"})
    cb_sc = (
        founded[founded["has_cb"] == 1]
        .groupby(keys, as_index=False)
        .size()
        .rename(columns={"size": "cb_startup_count"})
    )
    yc_sc = (
        founded[founded["has_yc"] == 1]
        .groupby(keys, as_index=False)
        .size()
        .rename(columns={"size": "yc_startup_count"})
    )
    adt_sc = (
        founded[founded["has_adt"] == 1]
        .groupby(keys, as_index=False)
        .size()
        .rename(columns={"size": "adt_startup_count"})
    )

    # Funding rounds & amounts (Crunchbase + ADT), never zero-filling undisclosed amounts
    rnd = funding_rounds.dropna(subset=["round_year"]).copy()
    rnd["year"] = rnd["round_year"].astype(int)
    rnd = rnd[rnd["year"].between(1949, 2026)]

    def _sum_valid(s: pd.Series) -> float | None:
        return float(s.sum(skipna=True)) if s.notna().any() else np.nan

    def _mean_valid(s: pd.Series) -> float | None:
        return float(s.mean(skipna=True)) if s.notna().any() else np.nan

    def _median_valid(s: pd.Series) -> float | None:
        return float(s.median(skipna=True)) if s.notna().any() else np.nan

    all_fd = rnd.groupby(keys, as_index=False).agg(
        funding_rounds=("startup_id", "count"),
        total_funding=("round_amount_usd", _sum_valid),
        average_funding=("round_amount_usd", _mean_valid),
        median_funding=("round_amount_usd", _median_valid),
    )
    cb_fd = (
        rnd[rnd["source"] == "crunchbase"]
        .groupby(keys, as_index=False)
        .agg(
            cb_funding_rounds=("startup_id", "count"),
            cb_total_funding=("round_amount_usd", _sum_valid),
        )
    )
    adt_fd = (
        rnd[rnd["source"] == "adt"]
        .groupby(keys, as_index=False)
        .agg(
            adt_funding_rounds=("startup_id", "count"),
            adt_total_funding=("round_amount_usd", _sum_valid),
        )
    )

    for tbl in (total_sc, cb_sc, yc_sc, adt_sc, all_fd, cb_fd, adt_fd):
        panel = panel.merge(tbl, on=keys, how="left")

    # Countries with zero startups across all sources in the unified directory stay NaN for startup_data_missing=1
    countries_with_startups = set(startups["country_iso3"].dropna().unique()) | set(
        funding_rounds["country_iso3"].dropna().unique()
    )
    panel["startup_data_missing"] = (~panel["country_iso3"].isin(countries_with_startups)).astype(int)

    # Flag when funding rounds were recorded in a cell, but all round amounts were undisclosed
    panel["funding_amount_missing"] = (
        (panel["funding_rounds"].fillna(0) > 0) & panel["total_funding"].isna()
    ).astype(int)
    return panel


def _add_exact_calendar_lags(panel: pd.DataFrame) -> pd.DataFrame:
    """
    Compute exact calendar-year (t - 1) lags via self-merge on year + 1.
    Prevents cross-technology leakage and prevents multi-year gap shifts.
    """
    macro_avail = [c for c in MACRO_LAG_COLS if c in panel.columns]
    macro_base = (
        panel[["country_iso3", "year", *macro_avail]]
        .drop_duplicates(subset=["country_iso3", "year"])
        .copy()
    )
    macro_base["year"] = macro_base["year"].astype(int) + 1
    macro_base = macro_base.rename(columns={c: f"{c}_lag1" for c in macro_avail})
    panel = panel.merge(macro_base, on=["country_iso3", "year"], how="left")

    tech_avail = [c for c in TECH_LAG_COLS if c in panel.columns]
    tech_base = panel[["country_iso3", "technology", "year", *tech_avail]].copy()
    tech_base["year"] = tech_base["year"].astype(int) + 1
    tech_base = tech_base.rename(columns={c: f"{c}_lag1" for c in tech_avail})
    panel = panel.merge(tech_base, on=["country_iso3", "technology", "year"], how="left")
    return panel


def _add_missing_flags(panel: pd.DataFrame) -> pd.DataFrame:
    all_numeric = [c for c in NUMERIC_FEATURES if c in panel.columns]
    for base in NUMERIC_FEATURES:
        lag = f"{base}_lag1"
        if lag in panel.columns:
            all_numeric.append(lag)
    flags = pd.DataFrame(
        {f"{col}_missing": panel[col].isna().astype(int) for col in all_numeric},
        index=panel.index,
    )
    return pd.concat([panel, flags], axis=1)


def _distribution_table(panel: pd.DataFrame, column: str) -> dict[str, float | int]:
    if column not in panel.columns:
        return {"count": 0, "min": np.nan, "p50": np.nan, "mean": np.nan, "max": np.nan}
    series = panel[column].dropna()
    if series.empty:
        return {"count": 0, "min": np.nan, "p50": np.nan, "mean": np.nan, "max": np.nan}
    return {
        "count": int(series.count()),
        "min": float(series.min()),
        "p50": float(series.median()),
        "mean": float(series.mean()),
        "max": float(series.max()),
    }


def _embed_histogram(panel: pd.DataFrame) -> str:
    cy = panel.drop_duplicates(subset=["country_iso3", "year"])
    series = cy["gdp_per_capita"].dropna()
    fig, ax = plt.subplots(figsize=(6, 3.5))
    if len(series) > 0:
        ax.hist(series, bins=40, color="#2c6faa", edgecolor="white")
    ax.set_title("Rozkład gdp_per_capita (World Bank, bieżące USD)")
    ax.set_xlabel("USD per capita")
    ax.set_ylabel("Liczba obserwacji kraj×rok")
    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", dpi=120)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _write_quality_report(
    config: ProjectConfig,
    panel: pd.DataFrame,
    meta: dict,
    dup_count: int,
) -> Path:
    report_dir = config.project_root / "report"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / "data_quality_report.html"

    missing_rates = []
    for col in panel.columns:
        if panel[col].dtype.kind in "iufc":
            rate = float(panel[col].isna().mean() * 100)
            missing_rates.append((col, rate))
    missing_rates.sort(key=lambda x: x[0])

    cy = panel.drop_duplicates(subset=["country_iso3", "year"])
    dist_rows = [
        ("conflict_events (kraj×rok)", _distribution_table(cy, "conflict_events")),
        ("military_spending (kraj×rok)", _distribution_table(cy, "military_spending")),
        ("nato_milex_usd_m (kraj×rok)", _distribution_table(cy, "nato_milex_usd_m")),
        ("gdp_per_capita (kraj×rok)", _distribution_table(cy, "gdp_per_capita")),
        ("rd_pct_gdp (kraj×rok)", _distribution_table(cy, "rd_pct_gdp")),
        ("rd_expenditure_eur_m (kraj×rok)", _distribution_table(cy, "rd_expenditure_eur_m")),
        ("total_funding (panel)", _distribution_table(panel, "total_funding")),
    ]

    hist_uri = _embed_histogram(panel)
    html_parts = [
        "<!DOCTYPE html><html lang='pl'><head><meta charset='utf-8'>",
        "<title>Raport jakości danych</title>",
        "<style>body{font-family:system-ui,sans-serif;margin:2rem;max-width:1100px}",
        "table{border-collapse:collapse;width:100%;margin:1rem 0}",
        "th,td{border:1px solid #ccc;padding:0.35rem 0.5rem;text-align:left}",
        "th{background:#f4f4f4}</style></head><body>",
        "<h1>Raport jakości danych — Defense Tech Investment</h1>",
        f"<p>Wiersze panelu: <b>{len(panel):,}</b>; lata: <b>{int(panel['year'].min())}–{int(panel['year'].max())}</b>; ",
        f"kraje: <b>{panel['country_iso3'].nunique()}</b>; regiony: <b>{panel['region'].nunique()}</b>; technologie: <b>{panel['technology'].nunique()}</b>.</p>",
        f"<p>Liczba zduplikowanych kluczy (country_iso3, technology, year): <b>{dup_count}</b> (wymagane 0).</p>",
        "<h2>Strategia imputacji i lagów</h2>",
        "<p>Brak imputacji wartości w CSV: pola liczbowe pozostają NaN, nieujawnione finansowanie (w tym 0 w Crunchbase) nigdy nie jest zapisywane jako $0. ",
        "Lagi <code>*_lag1</code> są wyznaczane przez dokładne złączenie kalendarzowe <code>year = t - 1</code> (bez przecieku między technologiami ani luk lat).</p>",
        "<h2>Źródła (8 zbiorów rzeczywistych)</h2><ul>",
        "<li>Crunchbase 2013 Snapshot (Kaggle: justinas/startup-investments)</li>",
        "<li>Y Combinator Companies Directory (Kaggle: sauravdas101/yc-companies)</li>",
        "<li>America Defense Tech (us_defense_tech_startups.csv)</li>",
        "<li>SIPRI Military Expenditure Database (1949–2025)</li>",
        "<li>NATO Defence Expenditure (2014–2026e, z flagą nato_is_estimate)</li>",
        "<li>UCDP GED 26.1 (konflikty zbrojne)</li>",
        "<li>Eurostat rd_e_gerdreg (TOTAL, MIO_EUR, poziom krajowy)</li>",
        "<li>World Bank Open Data API (GDP, GDP per capita, GDP growth, populacja, R&amp;D % PKB)</li>",
        "</ul>",
        "<h2>Rozkłady głównych zmiennych</h2><table><tr><th>Zmienna</th><th>n</th><th>min</th><th>p50</th><th>średnia</th><th>max</th></tr>",
    ]
    for name, stats in dist_rows:
        html_parts.append(
            f"<tr><td>{name}</td><td>{stats['count']}</td><td>{stats['min']}</td>"
            f"<td>{stats['p50']}</td><td>{stats['mean']}</td><td>{stats['max']}</td></tr>"
        )
    html_parts.append("</table>")
    html_parts.append(f"<p><img alt='histogram' src='data:image/png;base64,{hist_uri}' /></p>")
    html_parts.append("<h2>Braki według kolumn (%)</h2><table><tr><th>Kolumna</th><th>% NaN</th></tr>")
    for col, rate in missing_rates:
        html_parts.append(f"<tr><td>{col}</td><td>{rate:.2f}</td></tr>")
    html_parts.append("</table></body></html>")
    report_path.write_text("".join(html_parts), encoding="utf-8")
    logger.info("Zapisano raport jakości: %s", report_path)
    return report_path


def merge_cleaned_tables(config: ProjectConfig, cleaned_paths: dict[str, Path] | None = None) -> Path:
    logger.info("Rozpoczęcie scalania oczyszczonych tabel.")
    paths = cleaned_paths or _default_cleaned_paths(config)
    for key, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(f"Brak pliku {path} — uruchom etap clean ({key}).")

    startups = pd.read_csv(paths["startups"])
    funding_rounds = pd.read_csv(paths["funding_rounds"])
    ecosystem = pd.read_csv(paths["ecosystem"])
    conflicts = pd.read_csv(paths["conflicts"])
    economy = pd.read_csv(paths["economy"])
    meta = _load_meta(config)

    country_years = _country_year_index(conflicts, economy, startups, funding_rounds, ecosystem)
    scaffold = _build_scaffold(country_years)
    logger.info("Szkielet panelu: %d wierszy (country × technology × year).", len(scaffold))

    region_ucdp = conflicts.groupby("country_iso3")["ucdp_region"].agg(
        lambda s: s.dropna().iloc[0] if s.notna().any() else ""
    )
    region_sipri = economy.groupby("country_iso3")["sipri_region"].agg(
        lambda s: s.dropna().iloc[0] if s.notna().any() else ""
    )

    panel = scaffold.merge(
        conflicts.drop(columns=["ucdp_region"], errors="ignore"),
        on=["country_iso3", "year"],
        how="left",
    )
    econ_cols = [c for c in economy.columns if c not in {"sipri_region"}]
    panel = panel.merge(economy[econ_cols], on=["country_iso3", "year"], how="left")
    panel = panel.merge(ecosystem, on=["country_iso3", "year"], how="left")

    # Unified macro-region assignment
    panel["region"] = panel["country_iso3"].map(ISO3_TO_MACRO_REGION)
    missing_reg = panel["region"].isna() | (panel["region"] == "")
    if missing_reg.any():
        panel.loc[missing_reg, "region"] = panel.loc[missing_reg, "country_iso3"].map(region_ucdp)
    missing_reg = panel["region"].isna() | (panel["region"] == "")
    if missing_reg.any():
        panel.loc[missing_reg, "region"] = panel.loc[missing_reg, "country_iso3"].map(region_sipri)

    panel = _attach_startup_and_funding_columns(panel, startups, funding_rounds)
    panel = panel.sort_values(["country_iso3", "technology", "year"]).reset_index(drop=True)
    panel = _add_exact_calendar_lags(panel)
    panel = _add_missing_flags(panel)

    dup_count = int(panel.duplicated(subset=["country_iso3", "technology", "year"]).sum())
    if dup_count > 0:
        raise RuntimeError(
            f"Wykryto {dup_count} zduplikowanych kluczy (country_iso3, technology, year) — popraw czyszczenie."
        )

    out_path = config.final_dataset
    out_path.parent.mkdir(parents=True, exist_ok=True)
    panel.to_csv(out_path, index=False)
    logger.info("Zapisano zestaw scalony: %s (kształt=%s)", out_path, panel.shape)
    _write_quality_report(config, panel, meta, dup_count)
    logger.info("Zakończono scalanie.")
    return out_path
