"""Exploratory data analysis: descriptive stats, normality checks, charts, and hypothesis tests."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import ProjectConfig
from src.eda_helpers import (
    SPEARMAN_HEATMAP_COLS,
    TestOutcome,
    build_country_year,
    chi_square_crosstab,
    compute_descriptive_stats,
    compute_normality_diagnostics,
    holm_bonferroni,
    pairwise_spearman_matrix,
    pearson_vs_spearman_comparison,
    plot_funding_by_region,
    plot_funding_by_technology,
    plot_funding_over_time,
    plot_region_tech_heatmap,
    plot_scatter,
    plot_spearman_heatmap,
    plot_startups_by_region,
    plot_startups_by_technology,
    run_kruskal_wallis_by_column,
    select_crunchbase_scope,
    spearman_pair,
)
from src.io_checks import validate_processed_dataset

logger = logging.getLogger("defense_tech_investment")

REPORT_REL = Path("outputs") / "wyniki_eda.md"


def _format_p(p: float | None) -> str:
    if p is None:
        return "—"
    if p < 0.001:
        return "<0.001"
    return f"{p:.4f}"


def _test_row_markdown(t: TestOutcome) -> str:
    if t.skipped:
        return f"| {t.name} | — | {t.n} | — | — | pominięto: {t.skip_reason} |"
    holm = _format_p(t.holm_p)
    stat = "—" if t.statistic is None else f"{t.statistic:.4f}"
    notes = t.notes
    if t.group_ns:
        ns = ", ".join(f"{k}: n={v}" for k, v in sorted(t.group_ns.items()))
        notes = (notes + "; " if notes else "") + ns
    return (
        f"| {t.name} | {t.statistic_label}={stat} | {t.n} | {_format_p(t.raw_p)} | {holm} | {notes or '—'} |"
    )


def _write_report(
    path: Path,
    panel: pd.DataFrame,
    startups: pd.DataFrame,
    desc: pd.DataFrame,
    normality: list[dict[str, Any]],
    p_vs_s: list[dict[str, Any]],
    tech_counts: pd.DataFrame,
    region_counts: pd.DataFrame,
    tests: list[TestOutcome],
    chart_files: list[Path],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_countries = panel["country_iso3"].nunique()
    n_regions = panel["region"].nunique()
    n_tech = panel["technology"].nunique()
    year_min, year_max = int(panel["year"].min()), int(panel["year"].max())

    norm_df = pd.DataFrame(normality)
    pvs_df = pd.DataFrame(p_vs_s)

    lines: list[str] = [
        "# Raport EDA — Defense Tech Investment (analiza wieloregionalna)",
        "",
        "## Cel i zastrzeżenia metodologiczne",
        "",
        "**Przyczynowość:** Korelacje i testy statystyczne opisują wyłącznie **współwystępowanie** "
        "lub **związek statystyczny w próbie** — nie są dowodem przyczynowości.",
        "",
        "**Pokrycie danych i traktowanie braków:**",
        f"- Zbiór startupów po deduplikacji: **{len(startups)}** firm Defense Tech z **{startups['country_iso3'].nunique()}** krajów w **{startups['region'].nunique()}** makroregionach.",
        "- Firmy i rundy pochodzą z Crunchbase (stan na 2013 r.), czyli z tego samego zbioru co w modelach. Pominięto kategorię „Other Defense Tech”, bo trafiały do niej przypadkowe firmy.",
        "- W analizach **nie traktujemy NaN jako 0** i nie uzupełniamy brakujących kwot finansowania (w tym `raised_amount_usd <= 0` w Crunchbase).",
        "- Zmienne makroekonomiczne i konfliktowe są powtarzane dla każdej technologii; korelacje makro używają agregatu **kraj×rok** (jeden wiersz na parę), aby nie zawyżać N.",
        "",
        "## Wielkość próby",
        "",
        f"- Panel `final_dataset`: **{panel.shape[0]}** wierszy, **{n_countries}** krajów, **{n_regions}** regionów, **{n_tech}** technologii, lata **{year_min}–{year_max}**.",
        f"- Wiersze panelu z ujawnionym `total_funding`: **{int(panel['total_funding'].notna().sum())}**.",
        f"- Wiersze panelu z niepustym `startup_count`: **{int(panel['startup_count'].notna().sum())}**.",
        "",
        "## Statystyki opisowe",
        "",
        "Pełna tabela: `outputs/charts/descriptive_stats.csv`.",
        "",
        desc.to_markdown(index=False),
        "",
        "## Diagnostyka normalności i uzasadnienie metod nieparametrycznych",
        "",
        "Wszystkie badane zmienne ekonomiczne, konfliktowe i inwestycyjne wykazują silną skośność prawostronną oraz odrzucenie hipotezy normalności w teście Shapiro–Wilka (p < 0,001). "
        "Z tego względu w analizie podstawowej wybrano testy nieparametryczne (**Kruskal–Wallis**, **Spearman**, **chi-kwadrat**), odporne na wartości odstające i brak normalności.",
        "",
        norm_df.to_markdown(index=False) if not norm_df.empty else "_brak_",
        "",
        "### Porównanie wrażliwości: Pearson r vs Spearman rho",
        "",
        pvs_df.to_markdown(index=False) if not pvs_df.empty else "_brak_",
        "",
        "## Rozkłady firm według technologii i regionów",
        "",
        "### Według technologii",
        "",
        tech_counts.to_markdown(index=False) if not tech_counts.empty else "_brak_",
        "",
        "### Według makroregionu",
        "",
        region_counts.to_markdown(index=False) if not region_counts.empty else "_brak_",
        "",
        "## Testy statystyczne (korekta Holma–Bonferroniego)",
        "",
        "| Test | Statystyka | n | p surowe | p Holm | Uwagi |",
        "|------|------------|---|----------|--------|-------|",
    ]
    for t in tests:
        lines.append(_test_row_markdown(t))

    lines.extend(["", "## Pliki wykresów", ""])
    for cf in chart_files:
        lines.append(f"- `{cf.name}`")

    lines.extend(
        [
            "",
            "## Zależność obserwacji i interpretacja",
            "",
            "Obserwacje panelowe dla kolejnych lat tego samego kraju/regionu nie są w pełni niezależne (autokorelacja czasowa); p-wartości należy interpretować ostrożnie i opisowo.",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def run_statistical_analysis(config: ProjectConfig) -> pd.DataFrame:
    """Run full multi-regional EDA: stats, normality checks, charts, tests, JSON & Markdown reports."""
    logger.info("Rozpoczęcie analizy statystycznej (EDA).")
    panel = validate_processed_dataset(config)
    startups_path = config.cleaned_path("startups")
    if not startups_path.exists():
        raise FileNotFoundError(f"Brak pliku startupów: {startups_path}")
    startups = pd.read_csv(startups_path)
    panel, startups = select_crunchbase_scope(panel, startups)
    logger.info("Wczytano panel kształt=%s oraz startups_clean n=%s", panel.shape, len(startups))

    country_year = build_country_year(panel)
    config.outputs_charts.mkdir(parents=True, exist_ok=True)

    desc = compute_descriptive_stats(panel, country_year)
    desc_path = config.outputs_charts / "descriptive_stats.csv"
    desc.to_csv(desc_path, index=False)

    normality = compute_normality_diagnostics(panel, country_year)
    funding_rows = panel.loc[panel["total_funding"].notna()].copy()
    logger.info("Wiersze z ujawnionym total_funding: %s", len(funding_rows))

    chart_paths: list[Path] = []

    tech_counts = plot_startups_by_technology(startups, config.outputs_charts / "startups_by_technology.png")
    chart_paths.append(config.outputs_charts / "startups_by_technology.png")

    region_counts = plot_startups_by_region(startups, config.outputs_charts / "startups_by_region.png")
    chart_paths.append(config.outputs_charts / "startups_by_region.png")

    plot_region_tech_heatmap(startups, config.outputs_charts / "region_tech_heatmap.png")
    chart_paths.append(config.outputs_charts / "region_tech_heatmap.png")

    if not funding_rows.empty:
        plot_funding_by_region(funding_rows, config.outputs_charts / "funding_by_region.png")
        chart_paths.append(config.outputs_charts / "funding_by_region.png")
        plot_funding_by_technology(funding_rows, config.outputs_charts / "funding_by_technology.png")
        chart_paths.append(config.outputs_charts / "funding_by_technology.png")
        plot_funding_over_time(funding_rows, config.outputs_charts / "funding_over_time.png")
        chart_paths.append(config.outputs_charts / "funding_over_time.png")

        plot_scatter(
            funding_rows["conflict_intensity"],
            funding_rows["total_funding"],
            "Intensywność konfliktu (UCDP best, kraj×rok)",
            "Total funding (USD, skala log)",
            "Intensywność konfliktu vs ujawnione finansowanie",
            config.outputs_charts / "conflict_vs_funding.png",
            int((funding_rows["conflict_intensity"].notna() & funding_rows["total_funding"].notna()).sum()),
            log_y=True,
        )
        chart_paths.append(config.outputs_charts / "conflict_vs_funding.png")

        plot_scatter(
            funding_rows["military_spending"],
            funding_rows["total_funding"],
            "Wydatki wojskowe SIPRI (mln USD 2024, skala log)",
            "Total funding (USD, skala log)",
            "Wydatki wojskowe vs ujawnione finansowanie",
            config.outputs_charts / "military_vs_funding.png",
            int((funding_rows["military_spending"].notna() & funding_rows["total_funding"].notna()).sum()),
            log_x=True,
            log_y=True,
        )
        chart_paths.append(config.outputs_charts / "military_vs_funding.png")

        plot_scatter(
            funding_rows["ecosystem_startup_count"],
            funding_rows["total_funding"],
            "Liczba wszystkich nowych startupów w ekosystemie (kraj×rok, skala log)",
            "Total funding Defense Tech (USD, skala log)",
            "Aktywność ekosystemu startupowego vs finansowanie Defense Tech",
            config.outputs_charts / "ecosystem_vs_funding.png",
            int((funding_rows["ecosystem_startup_count"].notna() & funding_rows["total_funding"].notna()).sum()),
            log_x=True,
            log_y=True,
        )
        chart_paths.append(config.outputs_charts / "ecosystem_vs_funding.png")

    rho_matrix = pairwise_spearman_matrix(country_year, SPEARMAN_HEATMAP_COLS)
    plot_spearman_heatmap(rho_matrix, config.outputs_charts / "spearman_heatmap.png")
    chart_paths.append(config.outputs_charts / "spearman_heatmap.png")

    plot_scatter(
        country_year["rd_pct_gdp"],
        country_year["defense_startup_sum"],
        "Wydatki R&D (% PKB, World Bank)",
        "Liczba nowych startupów Defense Tech (kraj×rok)",
        "Nakłady na R&D (% PKB) vs aktywność startupów Defense Tech",
        config.outputs_charts / "rd_vs_startups.png",
        int((country_year["rd_pct_gdp"].notna() & country_year["defense_startup_sum"].notna()).sum()),
    )
    chart_paths.append(config.outputs_charts / "rd_vs_startups.png")

    # Hypothesis test family
    tests: list[TestOutcome] = [
        run_kruskal_wallis_by_column(
            funding_rows,
            "total_funding",
            "technology",
            "Kruskal–Wallis: total_funding wg technologii",
        ),
        run_kruskal_wallis_by_column(
            funding_rows,
            "total_funding",
            "region",
            "Kruskal–Wallis: total_funding wg regionu",
        ),
        chi_square_crosstab(
            startups,
            "region",
            "technology",
            "Chi-kwadrat: region × technologia (startups_clean)",
        ),
        chi_square_crosstab(
            startups.assign(
                funding_disclosed=startups["total_funding_amount_usd"].notna().map(
                    {True: "ujawnione", False: "brak"}
                )
            ),
            "technology",
            "funding_disclosed",
            "Chi-kwadrat: technologia × ujawnienie finansowania (startups_clean)",
        ),
        spearman_pair(
            country_year["military_spending"],
            country_year["defense_funding_sum"],
            "Spearman: military_spending vs defense_funding_sum (kraj×rok)",
            caveat_n="Agregat kraj×rok; współwystępowanie w próbie",
        ),
        spearman_pair(
            country_year["military_spending"],
            country_year["defense_startup_sum"],
            "Spearman: military_spending vs defense_startup_sum (kraj×rok)",
            caveat_n="Agregat kraj×rok",
        ),
        spearman_pair(
            country_year["conflict_intensity"],
            country_year["defense_funding_sum"],
            "Spearman: conflict_intensity vs defense_funding_sum (kraj×rok)",
            caveat_n="Agregat kraj×rok; brak interpretacji przyczynowej",
        ),
        spearman_pair(
            country_year["rd_pct_gdp"],
            country_year["defense_startup_sum"],
            "Spearman: rd_pct_gdp vs defense_startup_sum (kraj×rok)",
            caveat_n="World Bank R&D % PKB; agregat kraj×rok",
        ),
        spearman_pair(
            country_year["ecosystem_startup_count"],
            country_year["defense_funding_sum"],
            "Spearman: ecosystem_startup_count vs defense_funding_sum (kraj×rok)",
            caveat_n="Ekosystem ogółem (CB+YC) vs finansowanie Defense Tech",
        ),
    ]

    raw_ps = {t.name: t.raw_p for t in tests if t.raw_p is not None and not t.skipped}
    holm = holm_bonferroni(raw_ps)
    for t in tests:
        if t.name in holm:
            t.holm_p = holm[t.name]

    p_vs_s = pearson_vs_spearman_comparison(
        [
            ("military_spending vs defense_funding_sum (kraj×rok)", country_year["military_spending"], country_year["defense_funding_sum"]),
            ("conflict_intensity vs defense_funding_sum (kraj×rok)", country_year["conflict_intensity"], country_year["defense_funding_sum"]),
            ("rd_pct_gdp vs defense_startup_sum (kraj×rok)", country_year["rd_pct_gdp"], country_year["defense_startup_sum"]),
            ("ecosystem_startup_count vs defense_funding_sum (kraj×rok)", country_year["ecosystem_startup_count"], country_year["defense_funding_sum"]),
        ]
    )

    tech_table = tech_counts.rename(columns={"technology": "technologia", "count": "liczba_firm"})
    region_table = region_counts.rename(columns={"region": "region", "count": "liczba_firm"})
    report_path = config.project_root / REPORT_REL
    _write_report(
        report_path,
        panel,
        startups,
        desc,
        normality,
        p_vs_s,
        tech_table,
        region_table,
        tests,
        chart_paths,
    )

    eda_summary = {
        "panel_rows": int(len(panel)),
        "panel_countries": int(panel["country_iso3"].nunique()),
        "panel_regions": int(panel["region"].nunique()),
        "panel_year_min": int(panel["year"].min()),
        "panel_year_max": int(panel["year"].max()),
        "startups_total": int(len(startups)),
        "startups_countries": int(startups["country_iso3"].nunique()),
        "startups_by_technology": tech_table.to_dict(orient="records"),
        "startups_by_region": region_table.to_dict(orient="records"),
        "normality_tests": normality,
        "pearson_vs_spearman": p_vs_s,
        "hypothesis_tests": [
            {
                "name": t.name,
                "statistic_label": t.statistic_label,
                "statistic": t.statistic,
                "n": t.n,
                "raw_p": t.raw_p,
                "holm_p": t.holm_p,
                "skipped": t.skipped,
                "notes": t.notes,
                "group_ns": t.group_ns,
            }
            for t in tests
        ],
    }
    summary_path = config.outputs_charts / "eda_summary.json"
    summary_path.write_text(json.dumps(eda_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    logger.info("Zapisano raport EDA: %s oraz podsumowanie JSON: %s", report_path, summary_path)
    return panel
