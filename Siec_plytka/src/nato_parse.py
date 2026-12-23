"""Parse official NATO Defence Expenditure Excel tables into long country-year observations."""

from __future__ import annotations

import logging
import re
from pathlib import Path

import pandas as pd

from src.country_iso import SIPRI_COUNTRY_TO_ISO3

logger = logging.getLogger("defense_tech_investment")

NATO_COUNTRY_OVERRIDES: dict[str, str] = {
    "United States": "USA",
    "Türkiye": "TUR",
    "Turkey": "TUR",
    "Slovak Republic": "SVK",
    "Czechia": "CZE",
    "Czech Republic": "CZE",
    "North Macedonia": "MKD",
    "United Kingdom": "GBR",
}

NATO_SKIP_LABELS: frozenset[str] = frozenset(
    {
        "NATO Europe and Canada",
        "NATO Total",
    }
)

_YEAR_COL_RE = re.compile(r"^\s*((?:19|20)\d{2})(?:\.0+)?\s*(e)?\s*$", re.IGNORECASE)


def _nato_label_to_iso3(label: str) -> str | None:
    clean = label.rstrip("*").strip()
    if not clean or clean in NATO_SKIP_LABELS:
        return None
    if clean in NATO_COUNTRY_OVERRIDES:
        return NATO_COUNTRY_OVERRIDES[clean]
    return SIPRI_COUNTRY_TO_ISO3.get(clean)


def _parse_nato_first_block(
    xlsx_path: Path,
    sheet_name: str,
    value_col: str,
    *,
    include_estimate_flag: bool = False,
) -> pd.DataFrame:
    raw = pd.read_excel(xlsx_path, sheet_name=sheet_name, header=None, engine="openpyxl")
    header_idx: int | None = None
    year_cols: list[tuple[int, int, int]] = []  # (col_idx, year, is_estimate)

    for idx in range(min(10, len(raw))):
        row = raw.iloc[idx]
        found: list[tuple[int, int, int]] = []
        for col_idx in range(1, len(row)):
            val = row.iloc[col_idx]
            if pd.isna(val):
                continue
            m = _YEAR_COL_RE.match(str(val))
            if m:
                yr = int(m.group(1))
                is_est = 1 if m.group(2) else 0
                found.append((col_idx, yr, is_est))
        if len(found) >= 5:
            header_idx = idx
            year_cols = found
            break

    if header_idx is None:
        raise ValueError(f"NATO '{sheet_name}': nie znaleziono wiersza nagłówka z latami.")

    rows: list[dict[str, object]] = []
    for row_idx in range(header_idx + 1, len(raw)):
        first_cell = raw.iloc[row_idx, 0]
        if pd.isna(first_cell):
            # End of first sub-table block
            if rows:
                break
            continue
        label = str(first_cell).strip()
        if not label:
            if rows:
                break
            continue
        if label.rstrip("*").strip() in NATO_SKIP_LABELS:
            # Stop before stacked sub-tables (e.g. Constant 2021 prices or Personnel)
            if rows:
                break
            continue

        iso3 = _nato_label_to_iso3(label)
        if iso3 is None:
            logger.warning("NATO '%s': pominięto etykietę bez ISO3: %s", sheet_name, label)
            continue

        for col_idx, year, is_est in year_cols:
            cell = raw.iloc[row_idx, col_idx] if col_idx < raw.shape[1] else None
            val = pd.to_numeric(cell, errors="coerce")
            if pd.isna(val):
                continue
            entry: dict[str, object] = {
                "country_iso3": iso3,
                "year": year,
                value_col: float(val),
            }
            if include_estimate_flag:
                entry["nato_is_estimate"] = is_est
            rows.append(entry)

    return pd.DataFrame(rows)


def parse_nato_def_exp(xlsx_path: Path) -> pd.DataFrame:
    """
    Parse NATO Defence Expenditure Excel workbook (2014–2026e):
      - Table 2 (Current prices, Million USD) -> nato_milex_usd_m, nato_is_estimate
      - Table 3 (Share of real GDP, %)        -> nato_defense_gdp_pct
      - Table 8a (Equipment share, %)         -> nato_equipment_share_pct
    """
    t2 = _parse_nato_first_block(
        xlsx_path, "Table 2", "nato_milex_usd_m", include_estimate_flag=True
    )
    t3 = _parse_nato_first_block(xlsx_path, "Table 3", "nato_defense_gdp_pct")
    t8a = _parse_nato_first_block(xlsx_path, "Table 8a", "nato_equipment_share_pct")

    out = t2.merge(t3, on=["country_iso3", "year"], how="outer")
    out = out.merge(t8a, on=["country_iso3", "year"], how="outer")
    if "nato_is_estimate" in out.columns:
        out["nato_is_estimate"] = out["nato_is_estimate"].fillna(0).astype(int)
    out["year"] = out["year"].astype("Int64")
    logger.info(
        "NATO: sparsowano %d wierszy country×year (%d państw NATO, lata %s–%s).",
        len(out),
        out["country_iso3"].nunique(),
        int(out["year"].min()),
        int(out["year"].max()),
    )
    return out
