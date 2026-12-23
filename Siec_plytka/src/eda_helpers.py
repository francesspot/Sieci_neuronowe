"""Helpers for multi-regional exploratory data analysis (grain-aware stats, plots, tests)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from src.modeling_common import CB_FUNDING_MAX_YEAR, EXCLUDED_TECHNOLOGIES

plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["axes.titleweight"] = "bold"
plt.rcParams["axes.labelsize"] = 12
plt.rcParams["xtick.labelsize"] = 11
plt.rcParams["ytick.labelsize"] = 11
plt.rcParams["legend.fontsize"] = 11
sns.set_theme(style="whitegrid", font_scale=1.2)

PANEL_DESCRIPTOR_COLS: tuple[str, ...] = (
    "total_funding",
    "average_funding",
    "median_funding",
    "funding_rounds",
    "startup_count",
)

COUNTRY_YEAR_DESCRIPTOR_COLS: tuple[str, ...] = (
    "conflict_events",
    "conflict_intensity",
    "military_spending",
    "military_spending_growth",
    "defense_gdp_ratio",
    "gdp_per_capita",
    "gdp_growth_pct",
    "rd_pct_gdp",
    "rd_expenditure_eur_m",
    "rd_growth",
    "ecosystem_startup_count",
    "ecosystem_funding_usd",
)

SPEARMAN_HEATMAP_COLS: tuple[str, ...] = (
    "conflict_intensity",
    "conflict_events",
    "military_spending",
    "defense_gdp_ratio",
    "rd_pct_gdp",
    "gdp_per_capita",
    "ecosystem_startup_count",
    "defense_startup_sum",
    "defense_funding_sum",
)


def select_crunchbase_scope(panel: pd.DataFrame, startups: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Limit the EDA to the companies and years used by the models (Crunchbase, up to 2013)."""
    panel = panel[(panel["year"] <= CB_FUNDING_MAX_YEAR) & ~panel["technology"].isin(EXCLUDED_TECHNOLOGIES)].copy()
    panel["startup_count"] = panel["cb_startup_count"]
    startups = startups[(startups["has_cb"] == 1) & ~startups["technology"].isin(EXCLUDED_TECHNOLOGIES)].copy()
    return panel, startups


def build_country_year(panel: pd.DataFrame) -> pd.DataFrame:
    """One row per country_iso3 × year with aggregated defense startup/funding sums."""
    macro_cols = [c for c in COUNTRY_YEAR_DESCRIPTOR_COLS if c in panel.columns] + [
        "country_iso3",
        "year",
        "region",
    ]
    cy = panel.drop_duplicates(subset=["country_iso3", "year"])[macro_cols].copy()

    def _sum_nan(s: pd.Series) -> float | None:
        return float(s.sum(skipna=True)) if s.notna().any() else np.nan

    agg = (
        panel.groupby(["country_iso3", "year"], as_index=False)
        .agg(
            defense_startup_sum=("startup_count", _sum_nan),
            defense_funding_sum=("total_funding", _sum_nan),
            defense_rounds_sum=("funding_rounds", _sum_nan),
        )
    )
    return cy.merge(agg, on=["country_iso3", "year"], how="left")


def _describe_column(series: pd.Series) -> dict[str, float | int | str]:
    valid = pd.to_numeric(series, errors="coerce").dropna()
    n = int(valid.shape[0])
    total = int(series.shape[0])
    share_missing = float((total - n) / total) if total else float("nan")
    if n == 0:
        return {
            "count_nonnull": 0,
            "share_missing": share_missing,
            "mean": np.nan,
            "std": np.nan,
            "min": np.nan,
            "p25": np.nan,
            "p50": np.nan,
            "p75": np.nan,
            "max": np.nan,
            "skewness": np.nan,
            "kurtosis": np.nan,
        }
    desc = valid.describe(percentiles=[0.25, 0.5, 0.75])
    return {
        "count_nonnull": n,
        "share_missing": share_missing,
        "mean": float(desc["mean"]),
        "std": float(desc["std"]),
        "min": float(desc["min"]),
        "p25": float(desc["25%"]),
        "p50": float(desc["50%"]),
        "p75": float(desc["75%"]),
        "max": float(desc["max"]),
        "skewness": float(stats.skew(valid)) if n >= 3 else np.nan,
        "kurtosis": float(stats.kurtosis(valid)) if n >= 4 else np.nan,
    }


def compute_descriptive_stats(panel: pd.DataFrame, country_year: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for col in PANEL_DESCRIPTOR_COLS:
        if col not in panel.columns:
            continue
        stats_row = _describe_column(panel[col])
        stats_row["variable"] = col
        stats_row["grain"] = "panel (kraj×technologia×rok)"
        rows.append(stats_row)
    for col in COUNTRY_YEAR_DESCRIPTOR_COLS:
        if col not in country_year.columns:
            continue
        stats_row = _describe_column(country_year[col])
        stats_row["variable"] = col
        stats_row["grain"] = "kraj×rok"
        rows.append(stats_row)
    return pd.DataFrame(rows)


def compute_normality_diagnostics(panel: pd.DataFrame, country_year: pd.DataFrame) -> list[dict[str, Any]]:
    """Shapiro-Wilk normality tests (max n=5000 sample) + skewness to justify non-parametric methods."""
    targets = [
        ("total_funding", panel, "panel"),
        ("startup_count", panel, "panel"),
        ("military_spending", country_year, "kraj×rok"),
        ("gdp_per_capita", country_year, "kraj×rok"),
        ("rd_pct_gdp", country_year, "kraj×rok"),
        ("conflict_intensity", country_year, "kraj×rok"),
        ("ecosystem_startup_count", country_year, "kraj×rok"),
    ]
    out: list[dict[str, Any]] = []
    for col, frame, grain in targets:
        if col not in frame.columns:
            continue
        vals = pd.to_numeric(frame[col], errors="coerce").dropna()
        n_total = int(len(vals))
        if n_total < 8:
            continue
        sample = vals.sample(n=min(5000, n_total), random_state=42) if n_total > 5000 else vals
        w_stat, p_val = stats.shapiro(sample)
        out.append(
            {
                "variable": col,
                "grain": grain,
                "n_total": n_total,
                "n_tested": int(len(sample)),
                "shapiro_w": float(w_stat),
                "shapiro_p": float(p_val),
                "skewness": float(stats.skew(vals)),
                "kurtosis": float(stats.kurtosis(vals)),
                "normal_at_0_05": bool(p_val >= 0.05),
            }
        )
    return out


def pairwise_spearman_matrix(frame: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    cols = [c for c in columns if c in frame.columns]
    n = len(cols)
    rho = np.full((n, n), np.nan)
    for i, ci in enumerate(cols):
        for j, cj in enumerate(cols):
            if i == j:
                rho[i, j] = 1.0
                continue
            mask = frame[ci].notna() & frame[cj].notna()
            if mask.sum() < 3:
                continue
            rho[i, j], _ = stats.spearmanr(frame.loc[mask, ci], frame.loc[mask, cj])
    return pd.DataFrame(rho, index=cols, columns=cols)


def pearson_vs_spearman_comparison(
    pairs: list[tuple[str, pd.Series, pd.Series]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for label, x, y in pairs:
        mask = x.notna() & y.notna()
        n = int(mask.sum())
        if n < 3:
            continue
        xv = x.loc[mask].astype(float)
        yv = y.loc[mask].astype(float)
        pr, pp = stats.pearsonr(xv, yv)
        sr, sp = stats.spearmanr(xv, yv)
        rows.append(
            {
                "pair": label,
                "n": n,
                "pearson_r": float(pr),
                "pearson_p": float(pp),
                "spearman_rho": float(sr),
                "spearman_p": float(sp),
            }
        )
    return rows


@dataclass
class TestOutcome:
    name: str
    statistic: float | None
    statistic_label: str
    n: int | str
    raw_p: float | None
    holm_p: float | None = None
    skipped: bool = False
    skip_reason: str = ""
    notes: str = ""
    group_ns: dict[str, int] = field(default_factory=dict)


def holm_bonferroni(p_values: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjustment for a family of tests."""
    if not p_values:
        return {}
    sorted_items = sorted(p_values.items(), key=lambda x: x[1])
    m = len(sorted_items)
    adjusted: dict[str, float] = {}
    prev = 0.0
    for rank, (name, p) in enumerate(sorted_items):
        factor = m - rank
        adj = min(1.0, factor * p)
        prev = max(prev, adj)
        adjusted[name] = prev
    return adjusted


def run_kruskal_wallis_by_column(
    frame: pd.DataFrame,
    value_col: str,
    group_col: str,
    test_name: str,
) -> TestOutcome:
    subset = frame.loc[frame[value_col].notna() & frame[group_col].notna()]
    groups = []
    group_ns: dict[str, int] = {}
    for label, grp in subset.groupby(group_col, observed=True):
        vals = grp[value_col].dropna()
        if len(vals) == 0:
            continue
        groups.append(vals.values)
        group_ns[str(label)] = int(len(vals))
    if len(groups) < 2:
        return TestOutcome(
            name=test_name,
            statistic=None,
            statistic_label="H",
            n=int(subset.shape[0]),
            raw_p=None,
            skipped=True,
            skip_reason="mniej niż dwie grupy z danymi",
            group_ns=group_ns,
        )
    h_stat, p_val = stats.kruskal(*groups)
    notes = ""
    if any(n < 5 for n in group_ns.values()):
        notes = "co najmniej jedna grupa ma n<5"
    return TestOutcome(
        name=test_name,
        statistic=float(h_stat),
        statistic_label="H",
        n=int(subset.shape[0]),
        raw_p=float(p_val),
        group_ns=group_ns,
        notes=notes,
    )


def chi_square_crosstab(
    frame: pd.DataFrame,
    row_col: str,
    col_col: str,
    test_name: str,
) -> TestOutcome:
    df = frame.dropna(subset=[row_col, col_col]).copy()
    table = pd.crosstab(df[row_col], df[col_col])
    if table.shape[0] < 2 or table.shape[1] < 2:
        return TestOutcome(
            name=test_name,
            statistic=None,
            statistic_label="chi2",
            n=int(len(df)),
            raw_p=None,
            skipped=True,
            skip_reason="zbyt mało kategorii do tabeli kontyngencji (>=2x2)",
        )
    chi2, p_val, dof, expected = stats.chi2_contingency(table.values)
    min_expected = float(np.min(expected))
    low_cells = int((expected < 5).sum())
    notes = f"dof={dof}; min_expected={min_expected:.2f}"
    if min_expected < 5:
        notes += f" ({low_cells} komórek <5 — przybliżenie ostrożne)"
    return TestOutcome(
        name=test_name,
        statistic=float(chi2),
        statistic_label="chi2",
        n=int(len(df)),
        raw_p=float(p_val),
        notes=notes,
    )


def spearman_pair(
    x: pd.Series,
    y: pd.Series,
    test_name: str,
    *,
    caveat_n: str = "",
) -> TestOutcome:
    mask = x.notna() & y.notna()
    n = int(mask.sum())
    if n < 3:
        return TestOutcome(
            name=test_name,
            statistic=None,
            statistic_label="rho",
            n=n,
            raw_p=None,
            skipped=True,
            skip_reason="mniej niż 3 pary kompletnych obserwacji",
        )
    rho, p_val = stats.spearmanr(x.loc[mask], y.loc[mask])
    return TestOutcome(
        name=test_name,
        statistic=float(rho),
        statistic_label="rho",
        n=n,
        raw_p=float(p_val),
        notes=caveat_n.strip(),
    )


def save_figure(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()


def plot_startups_by_technology(startups: pd.DataFrame, path: Path) -> pd.DataFrame:
    counts = startups["technology"].value_counts().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(11, 5.5))
    counts.plot(kind="bar", ax=ax, color="#2563eb", edgecolor="#1e3a8a", linewidth=0.8)
    ax.set_title(
        f"Liczba startupów Defense Tech według kategorii technologii (N={len(startups)}, {startups['country_iso3'].nunique()} krajów)",
        fontsize=14,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Kategoria technologii", fontsize=12)
    ax.set_ylabel("Liczba firm", fontsize=12)
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right", fontsize=11)
    ax.set_ylim(0, counts.max() * 1.14)
    for idx, val in enumerate(counts.values):
        ax.text(idx, val + counts.max() * 0.015, str(val), ha="center", va="bottom", fontsize=11, fontweight="bold")
    save_figure(path)
    return counts.reset_index(name="count").rename(columns={"index": "technology"})


def plot_startups_by_region(startups: pd.DataFrame, path: Path) -> pd.DataFrame:
    counts = startups["region"].dropna().value_counts().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(10, 5.2))
    counts.plot(kind="bar", ax=ax, color="#0d9488", edgecolor="#115e59", linewidth=0.8)
    ax.set_title(
        f"Liczba startupów Defense Tech według makroregionów świata (N={int(counts.sum())})",
        fontsize=14,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Makroregion", fontsize=12)
    ax.set_ylabel("Liczba firm", fontsize=12)
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right", fontsize=11)
    ax.set_ylim(0, counts.max() * 1.14)
    for idx, val in enumerate(counts.values):
        ax.text(idx, val + counts.max() * 0.015, str(val), ha="center", va="bottom", fontsize=11, fontweight="bold")
    save_figure(path)
    return counts.reset_index(name="count").rename(columns={"index": "region"})


def plot_region_tech_heatmap(startups: pd.DataFrame, path: Path) -> None:
    ct = pd.crosstab(startups["region"], startups["technology"])
    fig, ax = plt.subplots(figsize=(11, 4.6))
    sns.heatmap(ct, annot=True, fmt="d", cmap="YlGnBu", ax=ax)
    ax.set_title("Rozkład startupów Defense Tech: Region × Technologia (liczba firm)")
    ax.set_xlabel("Technologia")
    ax.set_ylabel("Region")
    plt.setp(ax.get_xticklabels(), rotation=28, ha="right")
    save_figure(path)


def plot_funding_by_region(funding_rows: pd.DataFrame, path: Path) -> None:
    agg = (
        funding_rows.groupby("region", observed=True)["total_funding"]
        .agg(suma="sum", mediana="median", n="count")
        .reset_index()
        .sort_values("suma", ascending=False)
    )
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, col, title in zip(
        axes,
        ["suma", "mediana"],
        ["Suma", "Mediana (kraj × technologia × rok)"],
        strict=True,
    ):
        vals_m = agg[col] / 1e6
        bars = ax.bar(agg["region"], vals_m, color="#15803d")
        ax.set_title(title)
        ax.set_ylabel("Mln USD")
        ax.tick_params(axis="x", rotation=25)
        for bar, (_, row) in zip(bars, agg.iterrows(), strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"n={int(row['n'])}",
                ha="center",
                va="bottom",
                fontsize=9,
            )
    fig.suptitle("Ujawnione finansowanie Defense Tech wg regionu (obserwacje z kwotą > 0; NaN ≠ 0)")
    save_figure(path)


def plot_funding_by_technology(funding_rows: pd.DataFrame, path: Path) -> None:
    tech_order = sorted(funding_rows["technology"].unique())
    plot_df = funding_rows.copy()
    plot_df["log10_funding"] = np.log10(plot_df["total_funding"].clip(lower=1.0))
    fig, ax = plt.subplots(figsize=(11, 5.5))
    sns.boxplot(
        data=plot_df,
        x="technology",
        y="log10_funding",
        order=tech_order,
        ax=ax,
        color="#93c5fd",
    )
    counts = plot_df.groupby("technology", observed=True).size()
    ax.set_title("Rozkład ujawnionego total_funding według technologii (skala log10 USD)")
    ax.set_xlabel("Technologia")
    ax.set_ylabel("log10(Total funding USD)")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    ymax = plot_df["log10_funding"].max()
    for i, tech in enumerate(tech_order):
        if tech in counts.index:
            ax.text(i, ymax + 0.15, f"n={counts[tech]}", ha="center", fontsize=8)
    save_figure(path)


def plot_funding_over_time(funding_rows: pd.DataFrame, path: Path) -> None:
    recent = funding_rows[funding_rows["year"] >= 1999].copy()
    by_year = (
        recent.groupby("year", observed=True)["total_funding"]
        .agg(suma="sum", mediana="median", n="count")
        .reset_index()
        .sort_values("year")
    )
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(by_year["year"], by_year["suma"] / 1e6, marker="o", linewidth=2.4, markersize=7, label="Suma (mln USD)")
    ax.plot(by_year["year"], by_year["mediana"] / 1e6, marker="s", linewidth=2.2, markersize=6, label="Mediana (mln USD)")
    for _, row in by_year.iterrows():
        ax.annotate(
            f"n={int(row['n'])}",
            (row["year"], row["suma"] / 1e6),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=9.5,
            fontweight="bold",
        )
    ax.set_title("Ujawnione finansowanie Defense Tech w czasie (od 1999 r.; brak danych ≠ 0)", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Rok", fontsize=12)
    ax.set_ylabel("Mln USD", fontsize=12)
    ax.legend(fontsize=11, frameon=True)
    save_figure(path)


def plot_spearman_heatmap(rho: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 10.5))
    mask = np.triu(np.ones_like(rho, dtype=bool), k=1)
    sns.heatmap(
        rho,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 12, "weight": "bold"},
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.6,
        cbar_kws={"shrink": 0.82},
        ax=ax,
        mask=mask,
    )
    ax.set_title("Macierz korelacji Spearmana (ziarno kraj×rok)\n— eksploracyjna, bez korekty wielokrotności", fontsize=15, fontweight="bold", pad=14)
    plt.setp(ax.get_xticklabels(), rotation=32, ha="right", fontsize=11.5)
    plt.setp(ax.get_yticklabels(), rotation=0, fontsize=11.5)
    save_figure(path)


def plot_scatter(
    x: pd.Series,
    y: pd.Series,
    xlabel: str,
    ylabel: str,
    title: str,
    path: Path,
    n_note: int,
    *,
    log_x: bool = False,
    log_y: bool = False,
) -> None:
    mask = x.notna() & y.notna()
    xv = x.loc[mask].astype(float)
    yv = y.loc[mask].astype(float)
    if log_x:
        keep = xv > 0
        xv, yv = xv[keep], yv[keep]
    if log_y:
        keep = yv > 0
        xv, yv = xv[keep], yv[keep]
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.scatter(xv, yv, alpha=0.65, edgecolors="k", linewidths=0.4)
    if log_x:
        ax.set_xscale("log")
    if log_y:
        ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(f"{title}\n(n={len(xv)} — współwystępowanie w danych, bez interpretacji przyczynowej)")
    save_figure(path)
