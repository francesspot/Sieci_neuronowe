"""Parse SIPRI Milex wide Excel sheets into long country-year observations."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.country_iso import (
    SIPRI_MACRO_REGION,
    SIPRI_REGION_ROW_LABELS,
    sipri_label_to_iso3,
)

logger = logging.getLogger("defense_tech_investment")

MISSING_TOKENS = frozenset({"...", ". .", ".", "xxx", "xxx.", ""})


def _is_missing_cell(value: object) -> bool:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return True
    text = str(value).strip().lower()
    if text in MISSING_TOKENS or text == "nan":
        return True
    return False


def _to_float(value: object) -> float | None:
    if _is_missing_cell(value):
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        if isinstance(value, float) and np.isnan(value):
            return None
        return float(value)
    text = str(value).strip().replace(",", "")
    try:
        return float(text)
    except ValueError:
        return None


def _find_header_row(frame: pd.DataFrame) -> int:
    for idx in range(min(30, len(frame))):
        row = frame.iloc[idx]
        for col in range(min(6, len(row))):
            if str(row.iloc[col]).strip() == "Country":
                return idx
    raise ValueError("Nie znaleziono wiersza nagłówka SIPRI z etykietą 'Country'.")


def _row_label(row: pd.Series) -> str | None:
    for col in range(min(5, len(row))):
        value = row.iloc[col]
        if value is None or (isinstance(value, float) and np.isnan(value)):
            continue
        label = str(value).strip()
        if label and label.lower() != "nan":
            return label
    return None


def parse_sipri_wide_sheet(xlsx_path: str | pd.PathLike, sheet_name: str, value_column: str) -> pd.DataFrame:
    """
  Return long frame: country_iso3, year, <value_column>, sipri_region (macro, when known).
    """
    raw = pd.read_excel(xlsx_path, sheet_name=sheet_name, header=None, engine="openpyxl")
    header_idx = _find_header_row(raw)
    header = raw.iloc[header_idx]
    year_cols: list[tuple[int, int]] = []
    for col_idx, cell in enumerate(header):
        text = str(cell).strip()
        if text.isdigit() and len(text) == 4:
            year_cols.append((col_idx, int(text)))
    if not year_cols:
        raise ValueError(f"Arkusz SIPRI '{sheet_name}': brak kolumn lat.")

    rows: list[dict[str, object]] = []
    current_macro: str | None = None
    unmapped_labels: set[str] = set()

    for row_idx in range(header_idx + 1, len(raw)):
        row = raw.iloc[row_idx]
        label = _row_label(row)
        if not label:
            continue
        if label in SIPRI_REGION_ROW_LABELS:
            if label in SIPRI_MACRO_REGION:
                current_macro = SIPRI_MACRO_REGION[label]
            continue

        iso3 = sipri_label_to_iso3(label)
        if iso3 is None:
            unmapped_labels.add(label)
            continue

        for col_idx, year in year_cols:
            val = _to_float(row.iloc[col_idx] if col_idx < len(row) else None)
            if val is None:
                continue
            rows.append(
                {
                    "country_iso3": iso3,
                    "year": year,
                    value_column: val,
                    "sipri_region": current_macro or "",
                }
            )

    if unmapped_labels:
        logger.warning(
            "SIPRI '%s': pominięto %d etykiet bez mapowania ISO3, np. %s",
            sheet_name,
            len(unmapped_labels),
            ", ".join(sorted(unmapped_labels)[:8]),
        )

    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    agg = (
        frame.groupby(["country_iso3", "year"], as_index=False)
        .agg({value_column: "max", "sipri_region": lambda s: next((x for x in s if x), "")})
    )
    return agg


def sipri_country_regions(xlsx_path: str | pd.PathLike) -> dict[str, str]:
    """Best-effort macro-region per ISO3 from SIPRI grouping (first seen)."""
    wide = parse_sipri_wide_sheet(xlsx_path, "Constant (2024) US$", "_dummy")
    if wide.empty:
        return {}
    mapping: dict[str, str] = {}
    for _, row in wide.iterrows():
        iso = str(row["country_iso3"])
        reg = str(row.get("sipri_region", "") or "")
        if reg and iso not in mapping:
            mapping[iso] = reg
    return mapping