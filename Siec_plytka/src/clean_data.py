"""Clean all 8 real downloaded sources into processed country/startup/funding/economy tables."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import ProjectConfig
from src.country_iso import (
    ISO3_TO_MACRO_REGION,
    crunchbase_country_to_iso3,
    eurostat_geo_to_iso3,
    ucdp_to_iso3,
    yc_regions_to_iso3,
)
from src.funding_parse import parse_founded_year, parse_funding_text, parse_last_round
from src.nato_parse import parse_nato_def_exp
from src.sipri_parse import parse_sipri_wide_sheet
from src.technology_map import classify_company_text, map_sector

logger = logging.getLogger("defense_tech_investment")

STARTUPS_ADT_RAW = "data/raw/us_defense_tech_startups.csv"
CB_OBJECTS_RAW = "data/raw/manual/kaggle_startup_investments/objects.csv"
CB_ROUNDS_RAW = "data/raw/manual/kaggle_startup_investments/funding_rounds.csv"
YC_RAW = "data/raw/yc/yc_companies.csv"
UCDP_RAW = "data/raw/ucdp/GEDEvent_v26_1.csv"
SIPRI_RAW = "data/raw/SIPRI-Milex-data-1949-2025_v1.2.xlsx"
NATO_RAW = "data/raw/nato/def-exp-2026-en.xlsx"
EUROSTAT_RAW = "data/raw/eurostat/rd_e_gerdreg.sdmx.csv.gz"
WORLD_BANK_RAW = "data/raw/world_bank/world_bank_macro.csv"

QUALITY_META = "data/processed/clean_quality_meta.json"
PREPROCESSING_AUDIT = "data/processed/preprocessing_audit.json"
CLASSIFICATION_AUDIT = "outputs/defense_tech_classification_audit.csv"

_YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")
_CORP_SUFFIX_RE = re.compile(
    r"\b(inc|incorporated|llc|ltd|limited|corp|corporation|co|gmbh|ag|sa|sas|plc|pty)\b",
    re.IGNORECASE,
)


def _processed_path(config: ProjectConfig, name: str) -> Path:
    return (config.project_root / "data" / "processed" / name).resolve()


def _normalize_company_name(name: object) -> str:
    if name is None or (isinstance(name, float) and np.isnan(name)):
        return ""
    s = str(name).lower().strip()
    s = _CORP_SUFFIX_RE.sub(" ", s)
    return re.sub(r"[^a-z0-9]+", "", s)


def _extract_year(val: object) -> int | None:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    m = _YEAR_RE.search(str(val))
    if not m:
        return None
    yr = int(m.group(0))
    return yr if 1900 <= yr <= 2026 else None


def _consecutive_pct_change_grouped(df: pd.DataFrame, value_col: str) -> pd.Series:
    """Compute YoY % change ONLY when consecutive calendar years exist (year_diff == 1)."""
    prev_val = df.groupby("country_iso3")[value_col].shift(1).astype(float)
    curr_val = df[value_col].astype(float)
    yr_diff = df.groupby("country_iso3")["year"].diff()
    with np.errstate(divide="ignore", invalid="ignore"):
        pct = (curr_val - prev_val) / prev_val * 100.0
    valid = (yr_diff == 1) & prev_val.notna() & curr_val.notna() & (prev_val != 0)
    return pct.where(valid, np.nan)


def clean_adt_startups(config: ProjectConfig) -> tuple[pd.DataFrame, dict[str, Any]]:
    path = (config.project_root / STARTUPS_ADT_RAW).resolve()
    frame = pd.read_csv(path)
    logger.info("Startupy ADT: wczytano %d wierszy z %s.", len(frame), path)

    frame["country_iso3"] = "USA"
    frame["sector_original"] = frame["sector"]
    frame["technology"] = frame["sector"].map(map_sector)
    frame["technology_labels"] = frame["technology"]
    frame["matched_keywords"] = frame["sector"].fillna("").astype(str)
    frame["founded_year"] = frame["founded"].map(parse_founded_year)

    total_parsed = frame["total_funding"].map(parse_funding_text)
    frame["total_funding_amount_usd"] = [p.amount_usd for p in total_parsed]
    frame["total_funding_lower_bound_usd"] = [p.lower_bound_usd for p in total_parsed]
    frame["total_funding_upper_bound_usd"] = [p.upper_bound_usd for p in total_parsed]
    frame["total_funding_is_approximate"] = [p.funding_is_approximate for p in total_parsed]
    frame["total_funding_amount_missing"] = [p.amount_missing for p in total_parsed]

    rounds = frame["last_round"].map(parse_last_round)
    frame["round_amount_usd"] = [r[0] for r in rounds]
    frame["round_lower_bound_usd"] = [r[1] for r in rounds]
    frame["round_upper_bound_usd"] = [r[2] for r in rounds]
    frame["round_amount_is_approximate"] = [r[3] for r in rounds]
    frame["round_amount_missing"] = [r[4] for r in rounds]
    frame["round_year"] = [r[5] for r in rounds]
    frame["source"] = "adt"
    frame["startup_id"] = ["adt_" + str(i) for i in range(len(frame))]

    audit = {
        "raw_rows": int(len(frame)),
        "total_funding_point_amounts": int(frame["total_funding_amount_usd"].notna().sum()),
        "total_funding_missing": int(frame["total_funding_amount_missing"].sum()),
        "round_point_amounts": int(frame["round_amount_usd"].notna().sum()),
        "round_amount_missing": int(frame["round_amount_missing"].sum()),
        "founded_year_missing": int(frame["founded_year"].isna().sum()),
    }
    return frame, audit


def clean_crunchbase(
    config: ProjectConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any], pd.DataFrame]:
    """
    Process Crunchbase objects.csv + funding_rounds.csv:
      - Filter entity_type == 'Company'
      - Compute global ecosystem metrics BEFORE defense filtering
      - Apply two-stage Defense Tech classifier + export audit candidates
      - Treat raised_amount_usd <= 0 as NaN (undisclosed), never as $0
    """
    obj_path = (config.project_root / CB_OBJECTS_RAW).resolve()
    rnd_path = (config.project_root / CB_ROUNDS_RAW).resolve()

    usecols_obj = [
        "id",
        "entity_type",
        "name",
        "category_code",
        "status",
        "founded_at",
        "short_description",
        "description",
        "overview",
        "tag_list",
        "country_code",
        "funding_rounds",
        "funding_total_usd",
    ]
    raw_obj = pd.read_csv(obj_path, usecols=usecols_obj, low_memory=False)
    n_total_objects = int(len(raw_obj))

    comp = raw_obj[raw_obj["entity_type"] == "Company"].copy()
    n_companies = int(len(comp))

    comp["country_iso3"] = comp["country_code"].map(crunchbase_country_to_iso3)
    n_missing_or_unmapped_country = int(comp["country_iso3"].isna().sum())
    comp = comp[comp["country_iso3"].notna()].copy()
    comp["founded_year"] = comp["founded_at"].map(_extract_year)

    # Read funding rounds once and clean amounts (>0 only)
    usecols_rnd = ["funding_round_id", "object_id", "funded_at", "funding_round_type", "raised_amount_usd"]
    raw_rnd = pd.read_csv(rnd_path, usecols=usecols_rnd, low_memory=False)
    n_raw_rounds = int(len(raw_rnd))
    raw_rnd["round_year"] = raw_rnd["funded_at"].map(_extract_year)
    raw_rnd["raised_amount_usd"] = pd.to_numeric(raw_rnd["raised_amount_usd"], errors="coerce")
    n_zero_or_neg_rounds = int((raw_rnd["raised_amount_usd"] <= 0).sum())
    raw_rnd.loc[raw_rnd["raised_amount_usd"] <= 0, "raised_amount_usd"] = np.nan

    # Ecosystem totals BEFORE defense filtering
    eco_startups = (
        comp.dropna(subset=["founded_year"])
        .assign(year=lambda d: d["founded_year"].astype(int))
        .groupby(["country_iso3", "year"], as_index=False)
        .size()
        .rename(columns={"size": "cb_ecosystem_startups"})
    )
    comp_country_lookup = comp[["id", "country_iso3"]].drop_duplicates()
    eco_rnd = raw_rnd.merge(comp_country_lookup, left_on="object_id", right_on="id", how="inner")
    eco_funding = (
        eco_rnd.dropna(subset=["round_year"])
        .assign(year=lambda d: d["round_year"].astype(int))
        .groupby(["country_iso3", "year"], as_index=False)
        .agg(
            cb_ecosystem_funding_rounds=("funding_round_id", "count"),
            cb_ecosystem_funding_usd=("raised_amount_usd", lambda s: float(s.sum(skipna=True)) if s.notna().any() else np.nan),
        )
    )
    cb_eco = eco_startups.merge(eco_funding, on=["country_iso3", "year"], how="outer")

    # Stage 1 + 2 Defense Tech classification
    results = [
        classify_company_text(n, c, t, f"{sd or ''} {d or ''} {ov or ''}")
        for n, c, t, sd, d, ov in zip(
            comp["name"],
            comp["category_code"],
            comp["tag_list"],
            comp["short_description"],
            comp["description"],
            comp["overview"],
            strict=True,
        )
    ]
    comp["is_defense_tech"] = [r.is_defense_tech for r in results]
    comp["technology"] = [r.primary_technology for r in results]
    comp["technology_labels"] = [r.technology_labels for r in results]
    comp["matched_keywords"] = [r.matched_keywords for r in results]
    comp["exclusion_reason"] = [r.exclusion_reason for r in results]

    excl_counts = (
        comp.loc[~comp["is_defense_tech"], "exclusion_reason"]
        .value_counts()
        .to_dict()
    )

    def_comp = comp[comp["is_defense_tech"]].copy()
    def_comp["source"] = "crunchbase"
    def_comp["startup_id"] = "cb_" + def_comp["id"].astype(str)
    def_comp["total_funding_amount_usd"] = pd.to_numeric(def_comp["funding_total_usd"], errors="coerce")
    def_comp.loc[def_comp["total_funding_amount_usd"] <= 0, "total_funding_amount_usd"] = np.nan
    def_comp["total_funding_amount_missing"] = def_comp["total_funding_amount_usd"].isna().astype(int)

    # Link rounds for Defense Tech companies
    def_rnd = raw_rnd.merge(
        def_comp[["id", "startup_id", "name", "country_iso3", "technology", "technology_labels"]],
        left_on="object_id",
        right_on="id",
        how="inner",
    )
    def_rnd = def_rnd.rename(
        columns={
            "name": "company_name",
            "raised_amount_usd": "round_amount_usd",
            "funding_round_type": "round_type",
        }
    )
    def_rnd["amount_missing"] = def_rnd["round_amount_usd"].isna().astype(int)
    def_rnd["source"] = "crunchbase"
    def_rnd = def_rnd[
        [
            "startup_id",
            "company_name",
            "country_iso3",
            "technology",
            "technology_labels",
            "round_year",
            "round_amount_usd",
            "amount_missing",
            "round_type",
            "source",
        ]
    ].copy()

    # Build stratified sample for classification audit
    sample_parts: list[pd.DataFrame] = []
    for cat, grp in def_comp.groupby("technology"):
        take = grp.sample(n=min(15, len(grp)), random_state=42)
        sample_parts.append(take)
    rejected = comp[~comp["is_defense_tech"] & (comp["exclusion_reason"] != "no_defense_signal")]
    if not rejected.empty:
        sample_parts.append(rejected.sample(n=min(20, len(rejected)), random_state=42))
    audit_sample = pd.concat(sample_parts, ignore_index=True)[
        [
            "name",
            "country_iso3",
            "category_code",
            "tag_list",
            "is_defense_tech",
            "technology",
            "technology_labels",
            "matched_keywords",
            "exclusion_reason",
        ]
    ].copy()
    audit_sample["source"] = "crunchbase"

    audit = {
        "raw_objects_total": n_total_objects,
        "dropped_non_company_entities": n_total_objects - n_companies,
        "companies_total": n_companies,
        "dropped_unmapped_or_missing_country": n_missing_or_unmapped_country,
        "companies_valid_country": int(len(comp)),
        "defense_tech_matched": int(len(def_comp)),
        "defense_tech_countries": int(def_comp["country_iso3"].nunique()),
        "multi_label_count": int(def_comp["technology_labels"].str.contains(r"\|", regex=True).sum()),
        "exclusion_breakdown": {str(k): int(v) for k, v in excl_counts.items()},
        "raw_funding_rounds_total": n_raw_rounds,
        "zero_or_neg_amounts_set_to_nan": n_zero_or_neg_rounds,
        "defense_funding_rounds_total": int(len(def_rnd)),
        "defense_funding_rounds_disclosed": int(def_rnd["round_amount_usd"].notna().sum()),
        "defense_funding_countries_with_disclosed": int(
            def_rnd.loc[def_rnd["round_amount_usd"].notna(), "country_iso3"].nunique()
        ),
    }
    logger.info(
        "Crunchbase: %d firm -> %d Defense Tech (%d krajów), %d rund (%d z kwotą > 0).",
        n_companies,
        len(def_comp),
        def_comp["country_iso3"].nunique(),
        len(def_rnd),
        def_rnd["round_amount_usd"].notna().sum(),
    )
    return def_comp, def_rnd, cb_eco, eco_rnd, audit, audit_sample


def clean_yc(config: ProjectConfig) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], pd.DataFrame]:
    path = (config.project_root / YC_RAW).resolve()
    yc = pd.read_csv(path)
    n_total = int(len(yc))

    yc["country_iso3"] = yc["regions"].map(yc_regions_to_iso3)
    n_unmapped = int(yc["country_iso3"].isna().sum())
    yc_valid = yc[yc["country_iso3"].notna()].copy()

    # Founded year from batch first (e.g. 'Winter 2022'), fallback to launched_at
    yc_valid["founded_year"] = yc_valid["batch"].map(_extract_year)
    fallback_yr = yc_valid["launched_at"].map(_extract_year)
    yc_valid.loc[yc_valid["founded_year"].isna(), "founded_year"] = fallback_yr[yc_valid["founded_year"].isna()]

    yc_eco = (
        yc_valid.dropna(subset=["founded_year"])
        .assign(year=lambda d: d["founded_year"].astype(int))
        .groupby(["country_iso3", "year"], as_index=False)
        .size()
        .rename(columns={"size": "yc_ecosystem_startups"})
    )

    results = [
        classify_company_text(n, ind, "", f"{ol or ''} {ld or ''}")
        for n, ind, ol, ld in zip(
            yc_valid["name"],
            yc_valid["industries"],
            yc_valid["one_liner"],
            yc_valid["long_description"],
            strict=True,
        )
    ]
    yc_valid["is_defense_tech"] = [r.is_defense_tech for r in results]
    yc_valid["technology"] = [r.primary_technology for r in results]
    yc_valid["technology_labels"] = [r.technology_labels for r in results]
    yc_valid["matched_keywords"] = [r.matched_keywords for r in results]
    yc_valid["exclusion_reason"] = [r.exclusion_reason for r in results]

    def_yc = yc_valid[yc_valid["is_defense_tech"]].copy()
    def_yc["source"] = "yc"
    def_yc["startup_id"] = "yc_" + def_yc["id"].astype(str)

    audit_sample = def_yc.sample(n=min(30, len(def_yc)), random_state=42)[
        [
            "name",
            "country_iso3",
            "industries",
            "is_defense_tech",
            "technology",
            "technology_labels",
            "matched_keywords",
            "exclusion_reason",
        ]
    ].rename(columns={"industries": "category_code"}).copy()
    audit_sample["tag_list"] = ""
    audit_sample["source"] = "yc"

    audit = {
        "raw_rows": n_total,
        "dropped_remote_or_unspecified_country": n_unmapped,
        "valid_country_rows": int(len(yc_valid)),
        "defense_tech_matched": int(len(def_yc)),
        "defense_tech_countries": int(def_yc["country_iso3"].nunique()),
    }
    logger.info(
        "YC: %d firm (%d zmapowanych krajów) -> %d Defense Tech (%d krajów).",
        n_total,
        len(yc_valid),
        len(def_yc),
        def_yc["country_iso3"].nunique(),
    )
    return def_yc, yc_eco, audit, audit_sample


def unify_startups_and_funding(
    adt: pd.DataFrame,
    cb_def: pd.DataFrame,
    cb_rnd: pd.DataFrame,
    yc_def: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Combine ADT, Crunchbase, and YC Defense Tech startups with deduplication & provenance."""
    records: list[dict[str, Any]] = []
    seen: dict[tuple[str, str], int] = {}

    def _add_row(row_dict: dict[str, Any], src: str) -> None:
        norm = _normalize_company_name(row_dict["name"])
        iso = str(row_dict["country_iso3"])
        key = (norm, iso)
        if norm and key in seen:
            idx = seen[key]
            existing = records[idx]
            existing["sources"] = "|".join(sorted(set(existing["sources"].split("|") + [src])))
            existing[f"has_{src}"] = 1
            if existing["founded_year"] is None and row_dict["founded_year"] is not None:
                existing["founded_year"] = row_dict["founded_year"]
            if existing["total_funding_amount_usd"] is None and row_dict["total_funding_amount_usd"] is not None:
                existing["total_funding_amount_usd"] = row_dict["total_funding_amount_usd"]
                existing["total_funding_amount_missing"] = 0
            # Keep ADT explicit sector label over rule-based fallback when ADT matches
            if src == "adt":
                existing["technology"] = row_dict["technology"]
            return
        seen[key] = len(records)
        records.append(row_dict)

    for _, r in adt.iterrows():
        _add_row(
            {
                "startup_id": r["startup_id"],
                "name": r["name"],
                "country_iso3": r["country_iso3"],
                "region": ISO3_TO_MACRO_REGION.get(r["country_iso3"], "Americas"),
                "technology": r["technology"],
                "technology_labels": r["technology_labels"],
                "matched_keywords": r["matched_keywords"],
                "founded_year": int(r["founded_year"]) if pd.notna(r["founded_year"]) else None,
                "total_funding_amount_usd": float(r["total_funding_amount_usd"]) if pd.notna(r["total_funding_amount_usd"]) else None,
                "total_funding_amount_missing": int(r["total_funding_amount_missing"]),
                "round_amount_usd": float(r["round_amount_usd"]) if pd.notna(r["round_amount_usd"]) else None,
                "round_amount_missing": int(r["round_amount_missing"]),
                "round_year": int(r["round_year"]) if pd.notna(r["round_year"]) else None,
                "status": r.get("status"),
                "sources": "adt",
                "has_adt": 1,
                "has_cb": 0,
                "has_yc": 0,
            },
            "adt",
        )

    for _, r in cb_def.iterrows():
        _add_row(
            {
                "startup_id": r["startup_id"],
                "name": r["name"],
                "country_iso3": r["country_iso3"],
                "region": ISO3_TO_MACRO_REGION.get(r["country_iso3"], ""),
                "technology": r["technology"],
                "technology_labels": r["technology_labels"],
                "matched_keywords": r["matched_keywords"],
                "founded_year": int(r["founded_year"]) if pd.notna(r["founded_year"]) else None,
                "total_funding_amount_usd": float(r["total_funding_amount_usd"]) if pd.notna(r["total_funding_amount_usd"]) else None,
                "total_funding_amount_missing": int(r["total_funding_amount_missing"]),
                "round_amount_usd": None,
                "round_amount_missing": 1,
                "round_year": None,
                "status": r.get("status"),
                "sources": "cb",
                "has_adt": 0,
                "has_cb": 1,
                "has_yc": 0,
            },
            "cb",
        )

    for _, r in yc_def.iterrows():
        _add_row(
            {
                "startup_id": r["startup_id"],
                "name": r["name"],
                "country_iso3": r["country_iso3"],
                "region": ISO3_TO_MACRO_REGION.get(r["country_iso3"], ""),
                "technology": r["technology"],
                "technology_labels": r["technology_labels"],
                "matched_keywords": r["matched_keywords"],
                "founded_year": int(r["founded_year"]) if pd.notna(r["founded_year"]) else None,
                "total_funding_amount_usd": None,
                "total_funding_amount_missing": 1,
                "round_amount_usd": None,
                "round_amount_missing": 1,
                "round_year": None,
                "status": r.get("status"),
                "sources": "yc",
                "has_adt": 0,
                "has_cb": 0,
                "has_yc": 1,
            },
            "yc",
        )

    unified = pd.DataFrame(records)
    unified["founded_year"] = pd.to_numeric(unified["founded_year"], errors="coerce").astype("Int64")
    unified["round_year"] = pd.to_numeric(unified["round_year"], errors="coerce").astype("Int64")

    # Combine funding rounds (Crunchbase detailed rounds + ADT last_round)
    adt_rnd = adt.dropna(subset=["round_year"]).copy()
    adt_rnd = adt_rnd.rename(columns={"name": "company_name", "round_amount_missing": "amount_missing"})
    adt_rnd["round_type"] = adt_rnd["last_round"].astype(str).str.split(",").str[0].str.strip()
    adt_rnd["source"] = "adt"
    adt_rnd = adt_rnd[
        [
            "startup_id",
            "company_name",
            "country_iso3",
            "technology",
            "technology_labels",
            "round_year",
            "round_amount_usd",
            "amount_missing",
            "round_type",
            "source",
        ]
    ]
    all_rounds = pd.concat([cb_rnd, adt_rnd], ignore_index=True)
    all_rounds["round_year"] = pd.to_numeric(all_rounds["round_year"], errors="coerce").astype("Int64")
    all_rounds["region"] = all_rounds["country_iso3"].map(ISO3_TO_MACRO_REGION)

    raw_sum = len(adt) + len(cb_def) + len(yc_def)
    audit = {
        "pre_dedup_startups": int(raw_sum),
        "post_dedup_startups": int(len(unified)),
        "duplicates_merged": int(raw_sum - len(unified)),
        "unique_countries": int(unified["country_iso3"].nunique()),
        "unique_regions": int(unified["region"].nunique()),
        "total_funding_rounds_combined": int(len(all_rounds)),
        "disclosed_funding_rounds_combined": int(all_rounds["round_amount_usd"].notna().sum()),
    }
    return unified, all_rounds, audit


def clean_ucdp_conflicts(config: ProjectConfig) -> tuple[pd.DataFrame, list[str], dict[str, str], dict[str, Any]]:
    path = (config.project_root / UCDP_RAW).resolve()
    usecols = ["year", "country", "country_id", "region", "best"]
    chunks: list[pd.DataFrame] = []
    unmapped: set[str] = set()
    region_votes: dict[str, dict[str, int]] = {}
    total_events = 0

    for chunk in pd.read_csv(path, usecols=usecols, chunksize=200_000, low_memory=False):
        total_events += len(chunk)
        chunk["country_id"] = chunk["country_id"].astype(str).str.strip()
        chunk["iso3"] = [
            ucdp_to_iso3(c, cid) for c, cid in zip(chunk["country"], chunk["country_id"], strict=True)
        ]
        missing_mask = chunk["iso3"].isna()
        for _, row in chunk.loc[missing_mask, ["country", "country_id"]].drop_duplicates().iterrows():
            unmapped.add(f"{row['country']} (id={row['country_id']})")
        chunk = chunk.loc[~missing_mask].copy()
        if chunk.empty:
            continue
        for iso, reg in zip(chunk["iso3"], chunk["region"], strict=True):
            region_votes.setdefault(iso, {})
            reg_s = str(reg)
            region_votes[iso][reg_s] = region_votes[iso].get(reg_s, 0) + 1
        chunks.append(chunk)

    if not chunks:
        raise RuntimeError("UCDP GED: brak zmapowanych zdarzeń po czyszczeniu.")

    events = pd.concat(chunks, ignore_index=True)
    events["best"] = pd.to_numeric(events["best"], errors="coerce")
    events["year"] = pd.to_numeric(events["year"], errors="coerce").astype("Int64")

    grouped = events.groupby(["iso3", "year"], as_index=False).agg(
        conflict_events=("iso3", "size"),
        conflict_intensity=("best", lambda s: s.sum(skipna=True)),
        intensity_incomplete=("best", lambda s: int(s.isna().any())),
    )
    grouped = grouped.rename(columns={"iso3": "country_iso3"})

    country_span = grouped.groupby("country_iso3")["year"].agg(["min", "max"])
    expanded_frames: list[pd.DataFrame] = []
    for country_iso3, span in country_span.iterrows():
        years = range(int(span["min"]), int(span["max"]) + 1)
        scaffold = pd.DataFrame({"country_iso3": country_iso3, "year": list(years)})
        merged = scaffold.merge(grouped, on=["country_iso3", "year"], how="left")
        merged["conflict_events"] = merged["conflict_events"].fillna(0).astype(int)
        merged["conflict_intensity"] = merged["conflict_intensity"].fillna(0.0)
        merged["intensity_incomplete"] = merged["intensity_incomplete"].fillna(0).astype(int)
        expanded_frames.append(merged)

    panel = pd.concat(expanded_frames, ignore_index=True).sort_values(["country_iso3", "year"])
    panel["conflict_trend"] = panel.groupby("country_iso3")["conflict_intensity"].diff()

    country_region: dict[str, str] = {
        iso: max(votes, key=votes.get)  # type: ignore[arg-type]
        for iso, votes in region_votes.items()
    }
    panel["ucdp_region"] = panel["country_iso3"].map(country_region)

    audit = {
        "raw_events": total_events,
        "country_year_rows": int(len(panel)),
        "countries": int(panel["country_iso3"].nunique()),
        "year_min": int(panel["year"].min()),
        "year_max": int(panel["year"].max()),
        "unmapped_labels": sorted(unmapped),
    }
    logger.info(
        "UCDP: panel country×year=%d (kraje=%d, lata %d–%d).",
        len(panel),
        panel["country_iso3"].nunique(),
        int(panel["year"].min()),
        int(panel["year"].max()),
    )
    return panel, sorted(unmapped), country_region, audit


def clean_economy(config: ProjectConfig) -> tuple[pd.DataFrame, list[str], dict[str, Any]]:
    # 1. SIPRI Milex (Constant 2024 USD M & Share of GDP as decimal fraction)
    sipri_path = (config.project_root / SIPRI_RAW).resolve()
    milex = parse_sipri_wide_sheet(sipri_path, "Constant (2024) US$", "military_spending")
    gdp_share = parse_sipri_wide_sheet(sipri_path, "Share of GDP", "defense_gdp_ratio")
    economy = milex.merge(gdp_share, on=["country_iso3", "year"], how="outer", suffixes=("", "_gdp"))
    if "sipri_region_gdp" in economy.columns:
        economy["sipri_region"] = economy["sipri_region"].fillna(economy["sipri_region_gdp"])
        economy = economy.drop(columns=["sipri_region_gdp"])

    # 2. NATO Defence Expenditure (2014–2026e)
    nato_path = (config.project_root / NATO_RAW).resolve()
    nato = parse_nato_def_exp(nato_path)
    economy = economy.merge(nato, on=["country_iso3", "year"], how="outer")

    # 3. World Bank Macro (replaces broken 100x SIPRI gdp_per_capita proxy)
    wb_path = (config.project_root / WORLD_BANK_RAW).resolve()
    wb = pd.read_csv(wb_path)
    wb_raw_rows = int(len(wb))
    wb = wb[wb["country_iso3"].isin(ISO3_TO_MACRO_REGION)].copy()
    wb["year"] = pd.to_numeric(wb["year"], errors="coerce").astype("Int64")
    economy = economy.merge(wb, on=["country_iso3", "year"], how="outer")

    # 4. Eurostat GERD (MIO_EUR, national TOTAL)
    euro_path = (config.project_root / EUROSTAT_RAW).resolve()
    euro = pd.read_csv(
        euro_path,
        usecols=["sectperf", "unit", "geo", "TIME_PERIOD", "OBS_VALUE"],
        compression="gzip",
    )
    euro_raw_rows = int(len(euro))
    euro = euro[(euro["sectperf"] == "TOTAL") & (euro["unit"] == "MIO_EUR")].copy()
    euro["geo"] = euro["geo"].astype(str)
    euro = euro[euro["geo"].str.len() == 2]
    unmapped_geo: set[str] = set()

    def _map_geo(g: str) -> str | None:
        iso = eurostat_geo_to_iso3(g)
        if iso is None:
            unmapped_geo.add(str(g))
        return iso

    euro["country_iso3"] = euro["geo"].map(_map_geo)
    euro = euro.dropna(subset=["country_iso3"])
    euro["year"] = pd.to_numeric(euro["TIME_PERIOD"], errors="coerce").astype("Int64")
    euro["rd_expenditure_eur_m"] = pd.to_numeric(euro["OBS_VALUE"], errors="coerce")
    rd = euro.groupby(["country_iso3", "year"], as_index=False)["rd_expenditure_eur_m"].max()

    economy = economy.merge(rd, on=["country_iso3", "year"], how="outer")
    value_cols = [
        "military_spending",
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
    ]
    has_obs = economy[value_cols].notna().any(axis=1)
    economy = economy.loc[has_obs].copy()

    economy = economy.sort_values(["country_iso3", "year"]).reset_index(drop=True)
    # Consecutive calendar-year growth ONLY (year_diff == 1)
    economy["military_spending_growth"] = _consecutive_pct_change_grouped(economy, "military_spending")
    economy["rd_growth"] = _consecutive_pct_change_grouped(economy, "rd_expenditure_eur_m")

    audit = {
        "sipri_rows": int(len(milex)),
        "nato_rows": int(len(nato)),
        "world_bank_raw_rows": wb_raw_rows,
        "world_bank_sovereign_rows": int(len(wb)),
        "eurostat_raw_rows": euro_raw_rows,
        "eurostat_national_total_mio_eur_rows": int(len(rd)),
        "economy_merged_rows": int(len(economy)),
        "economy_countries": int(economy["country_iso3"].nunique()),
        "gdp_per_capita_median_usd": float(economy["gdp_per_capita"].median()),
        "gdp_per_capita_max_usd": float(economy["gdp_per_capita"].max()),
    }
    logger.info(
        "Ekonomia (SIPRI+NATO+WorldBank+Eurostat): %d wierszy country×year, kraje=%d, mediana gdp_per_capita=%.2f USD.",
        len(economy),
        economy["country_iso3"].nunique(),
        audit["gdp_per_capita_median_usd"],
    )
    return economy, sorted(unmapped_geo), audit


def clean_raw_tables(config: ProjectConfig) -> dict[str, Path]:
    """Build all cleaned processed tables and preprocessing audit artifacts."""
    logger.info("Rozpoczęcie czyszczenia 8 rzeczywistych źródeł danych.")
    processed = config.project_root / "data" / "processed"
    processed.mkdir(parents=True, exist_ok=True)

    adt, adt_audit = clean_adt_startups(config)
    cb_def, cb_rnd, cb_eco, _, cb_audit, cb_sample = clean_crunchbase(config)
    yc_def, yc_eco, yc_audit, yc_sample = clean_yc(config)

    startups, funding_rounds, unify_audit = unify_startups_and_funding(adt, cb_def, cb_rnd, yc_def)

    startups_path = _processed_path(config, "startups_clean.csv")
    startups.to_csv(startups_path, index=False)
    rounds_path = _processed_path(config, "funding_rounds_clean.csv")
    funding_rounds.to_csv(rounds_path, index=False)

    ecosystem = cb_eco.merge(yc_eco, on=["country_iso3", "year"], how="outer")
    ecosystem["ecosystem_startup_count"] = (
        ecosystem[["cb_ecosystem_startups", "yc_ecosystem_startups"]]
        .sum(axis=1, min_count=1)
    )
    ecosystem["ecosystem_funding_usd"] = ecosystem["cb_ecosystem_funding_usd"]
    ecosystem["ecosystem_funding_rounds"] = ecosystem["cb_ecosystem_funding_rounds"]
    ecosystem = ecosystem.sort_values(["country_iso3", "year"]).reset_index(drop=True)
    eco_path = _processed_path(config, "ecosystem_country_year.csv")
    ecosystem.to_csv(eco_path, index=False)

    audit_df = pd.concat([cb_sample, yc_sample], ignore_index=True)
    audit_csv_path = (config.project_root / CLASSIFICATION_AUDIT).resolve()
    audit_csv_path.parent.mkdir(parents=True, exist_ok=True)
    audit_df.to_csv(audit_csv_path, index=False)

    conflicts, ucdp_unmapped, ucdp_regions, ucdp_audit = clean_ucdp_conflicts(config)
    conflicts_path = _processed_path(config, "conflicts_country_year.csv")
    conflicts.to_csv(conflicts_path, index=False)

    economy, euro_unmapped, econ_audit = clean_economy(config)
    economy_path = _processed_path(config, "economy_country_year.csv")
    economy.to_csv(economy_path, index=False)

    meta = {
        "ucdp_unmapped": ucdp_unmapped,
        "eurostat_unmapped_geo": euro_unmapped,
        "funding_stats": adt_audit,
        "kaggle_available": True,
        "ucdp_country_regions": ucdp_regions,
    }
    meta_path = _processed_path(config, "clean_quality_meta.json")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    preprocessing_audit = {
        "adt": adt_audit,
        "crunchbase": cb_audit,
        "yc": yc_audit,
        "unification": unify_audit,
        "ecosystem_rows": int(len(ecosystem)),
        "ucdp": ucdp_audit,
        "economy": econ_audit,
        "removed_columns_and_reasons": [
            {
                "column": "milex_per_capita_current_usd (SIPRI proxy)",
                "reason": "Zastąpiono bezpośrednim wskaźnikiem World Bank NY.GDP.PCAP.CD; poprzedni iloraz z defense_gdp_ratio/100 zawyżał PKB per capita 100-krotnie.",
            },
            {
                "column": "objects.csv non-Company entities (Person, Product, FinancialOrg)",
                "reason": "Pozostawiono wyłącznie entity_type=='Company', aby nie mieszać osób fizycznych i funduszy ze startupami.",
            },
            {
                "column": "objects.csv rows without valid ISO-3 country_code",
                "reason": "Usunięto podmioty bez przypisania państwowego (zmapowano jedynie historyczne ROM->ROU).",
            },
            {
                "column": "yc_companies.csv rows with Remote/Unspecified only",
                "reason": "Brak możliwości rzetelnego przypisania kraju ISO-3 dla firm oznaczonych wyłącznie jako Remote lub Unspecified.",
            },
            {
                "column": "Eurostat NUTS2 subnational rows (len(geo)>2) & non-TOTAL/non-MIO_EUR",
                "reason": "Ujednolicono ziarno do poziomu krajowego (len(geo)==2, sectperf==TOTAL, unit==MIO_EUR), ponieważ startupy i wskaźniki makro nie mają spójnego pokrycia NUTS2 globalnie.",
            },
            {
                "column": "SIPRI historical dissolved states (USSR, Yugoslavia, Czechoslovakia, GDR)",
                "reason": "Brak stabilnego mapowania 1:1 na współczesne kody ISO 3166-1 alpha-3.",
            },
            {
                "column": "NATO aggregate rows (NATO Europe and Canada, NATO Total) & sub-tables",
                "reason": "Usunięto agregaty ponadnarodowe oraz powtórzone podtabele, zachowując jednostkę państwo×rok i flagę nato_is_estimate dla lat 2025e–2026e.",
            },
        ],
    }
    audit_json_path = _processed_path(config, "preprocessing_audit.json")
    audit_json_path.write_text(
        json.dumps(preprocessing_audit, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    outputs = {
        "startups": startups_path,
        "funding_rounds": rounds_path,
        "ecosystem": eco_path,
        "conflicts": conflicts_path,
        "economy": economy_path,
    }
    logger.info("Zakończono czyszczenie (%d tabel produkcyjnych).", len(outputs))
    return outputs
