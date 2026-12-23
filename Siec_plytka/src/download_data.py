"""Download official raw datasets and verify that they are complete."""

from __future__ import annotations

import csv
import gzip
import json
import logging
import os
import time
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd

from src.config import AcquisitionSourceConfig, ProjectConfig
from src.exceptions import DataAcquisitionError
from src.io_checks import collect_raw_source_issues, raise_if_issues

logger = logging.getLogger("defense_tech_investment")

RETRYABLE_HTTP_CODES = {429, 500, 502, 503, 504}
BACKOFF_SECONDS = (1, 2, 4)
DOWNLOAD_TIMEOUT = 120
MAX_ATTEMPTS = 3

ZIP_MAGIC = b"PK\x03\x04"
GZIP_MAGIC = b"\x1f\x8b"


def verify_raw_sources(config: ProjectConfig) -> None:
    """Raise MissingDataError listing every raw file that is missing or empty."""
    logger.info("Weryfikacja źródeł surowych w %s", config.project_root)
    issues = collect_raw_source_issues(config)
    if issues:
        logger.error("Wykryto %d problemów z danymi surowymi.", len(issues))
        raise_if_issues(issues)
    logger.info("Wszystkie skonfigurowane pliki surowe zawierają co najmniej jeden wiersz danych.")


@dataclass
class SourceRecord:
    id: str
    status: str
    local_path: str
    dataset_version: str
    source_url: str
    source_page: str
    license: str
    downloaded_at: str | None = None
    record_count: int | None = None
    columns_found: list[str] = field(default_factory=list)
    columns_missing: list[str] = field(default_factory=list)
    error: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_metadata_entry(self) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "id": self.id,
            "downloaded_at": self.downloaded_at,
            "dataset_version": self.dataset_version,
            "source_url": self.source_url,
            "source_page": self.source_page,
            "license": self.license,
            "local_path": self.local_path,
            "status": self.status,
            "record_count": self.record_count,
            "columns_found": self.columns_found,
            "columns_missing": self.columns_missing,
            "error": self.error,
        }
        if self.extra:
            entry["details"] = self.extra
        return entry

    def automatic_failure(self) -> bool:
        if self.status in ("failed", "invalid_columns"):
            return True
        return False


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _rel_path(project_root: Path, path: Path) -> str:
    try:
        return str(path.resolve().relative_to(project_root.resolve()))
    except ValueError:
        return str(path)


def _non_empty_file(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _read_csv_header(path: Path, *, encoding: str = "utf-8") -> list[str]:
    with path.open(encoding=encoding, newline="") as handle:
        reader = csv.reader(handle)
        row = next(reader, None)
    if not row:
        return []
    return [str(c).strip() for c in row]


def _count_csv_data_rows(path: Path, *, encoding: str = "utf-8") -> int:
    with path.open(encoding=encoding, newline="") as handle:
        reader = csv.reader(handle)
        next(reader, None)
        return sum(1 for _ in reader)


def _count_gzip_csv_data_rows(path: Path) -> tuple[list[str], int]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None) or []
        count = sum(1 for _ in reader)
    return [str(c).strip() for c in header], count


def _validate_required_columns(
    header: list[str],
    required: tuple[str, ...],
) -> list[str]:
    header_set = {h.strip() for h in header}
    return [c for c in required if c not in header_set]


def _validate_column_groups(
    header: list[str],
    groups: dict[str, tuple[str, ...]] | None,
) -> tuple[list[str], dict[str, str]]:
    """Return missing group keys and mapping group -> matched column name."""
    if not groups:
        return [], {}
    header_set = {h.strip() for h in header}
    missing: list[str] = []
    matched: dict[str, str] = {}
    for group_name, candidates in groups.items():
        found = next((c for c in candidates if c in header_set), None)
        if found is None:
            missing.append(group_name)
        else:
            matched[group_name] = found
    return missing, matched


def _http_download(
    url: str,
    dest: Path,
    *,
    user_agent: str,
    magic_check: bytes | None = None,
) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_suffix(dest.suffix + ".part")
    if part_path.exists():
        part_path.unlink()

    last_error: Exception | None = None
    for attempt in range(MAX_ATTEMPTS):
        wait = BACKOFF_SECONDS[min(attempt, len(BACKOFF_SECONDS) - 1)]
        if attempt > 0:
            logger.info("Ponawianie pobierania (%d/%d) za %ds: %s", attempt + 1, MAX_ATTEMPTS, wait, url)
            time.sleep(wait)
        logger.info("Próba pobierania (%d/%d): %s", attempt + 1, MAX_ATTEMPTS, url)
        try:
            request = Request(url, headers={"User-Agent": user_agent})
            with urlopen(request, timeout=DOWNLOAD_TIMEOUT) as response:
                status = getattr(response, "status", None) or response.getcode()
                if status and int(status) >= 400:
                    raise HTTPError(url, int(status), f"HTTP {status}", response.headers, None)
                data = response.read()
            if not data:
                raise ValueError("Pusta odpowiedź HTTP.")
            if magic_check and not data.startswith(magic_check):
                raise ValueError(f"Nieoczekiwany nagłówek pliku (magic bytes).")
            with part_path.open("wb") as handle:
                handle.write(data)
            os.replace(part_path, dest)
            logger.info("Zapisano: %s (%d bajtów)", dest, len(data))
            return
        except HTTPError as exc:
            last_error = exc
            code = exc.code
            if code in (403, 404):
                logger.error("Pobieranie przerwane (HTTP %d, bez ponowienia): %s", code, url)
                break
            if code not in RETRYABLE_HTTP_CODES:
                logger.error("Pobieranie nieudane (HTTP %d): %s", code, url)
                break
            logger.warning("HTTP %d — ponowienie możliwe.", code)
        except (URLError, TimeoutError, OSError, ValueError) as exc:
            last_error = exc
            logger.warning("Błąd pobierania: %s", exc)
        finally:
            if part_path.exists() and not dest.exists():
                part_path.unlink(missing_ok=True)

    if part_path.exists():
        part_path.unlink(missing_ok=True)
    raise RuntimeError(f"Nie udało się pobrać {url}: {last_error}")


def _download_if_needed(
    source: AcquisitionSourceConfig,
    dest: Path,
    *,
    user_agent: str,
    magic_check: bytes | None,
) -> tuple[str, str | None]:
    """Return (status, downloaded_at iso or None)."""
    if _non_empty_file(dest):
        logger.info("Pominięto pobieranie — istnieje niepusty plik: %s", dest)
        return "skipped_existing", None
    _http_download(source.source_url, dest, user_agent=user_agent, magic_check=magic_check)
    return "downloaded", _utc_now_iso()


def _extract_zip_members(zip_path: Path, extract_dir: Path, members: list[str] | None = None) -> list[Path]:
    """Extract CSV members from zip archive without overwriting existing non-empty files."""
    if not _non_empty_file(zip_path):
        raise FileNotFoundError(f"Brak archiwum ZIP: {zip_path}")
    extract_dir.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    with zipfile.ZipFile(zip_path, "r") as archive:
        for member in archive.namelist():
            if not member.lower().endswith(".csv"):
                continue
            name = Path(member).name
            if members is not None and name not in members:
                continue
            dest = extract_dir / name
            if _non_empty_file(dest):
                extracted.append(dest)
                continue
            if dest.exists() and dest.stat().st_size == 0:
                dest.unlink()
            logger.info("Rozpakowywanie %s z %s", name, zip_path)
            with archive.open(member) as src, dest.open("wb") as dst:
                while True:
                    chunk = src.read(1024 * 1024)
                    if not chunk:
                        break
                    dst.write(chunk)
            extracted.append(dest)
    return extracted


def _process_kaggle(
    source: AcquisitionSourceConfig,
    config: ProjectConfig,
    user_agent: str,
) -> SourceRecord:
    root = config.project_root
    zip_path = (root / source.local_path).resolve()
    extract_dir = (root / (source.extract_dir or "data/raw/manual/kaggle_startup_investments")).resolve()
    expected_csv = source.expected_csv_name or "objects.csv"
    record = SourceRecord(
        id=source.id,
        status="failed",
        local_path=source.local_path,
        dataset_version=source.dataset_version,
        source_url=source.source_url,
        source_page=source.source_page,
        license=source.license,
    )
    try:
        status, downloaded_at = _download_if_needed(
            source, zip_path, user_agent=user_agent, magic_check=ZIP_MAGIC
        )
        record.status = status
        record.downloaded_at = downloaded_at
        csv_paths = _extract_zip_members(zip_path, extract_dir)
        target_csv = extract_dir / expected_csv
        if not _non_empty_file(target_csv):
            raise FileNotFoundError(f"Brak rozpakowanego pliku {expected_csv} w {extract_dir}")
        header = _read_csv_header(target_csv)
        record.columns_found = header
        missing = _validate_required_columns(header, source.required_columns)
        record.columns_missing = missing
        if missing:
            record.status = "invalid_columns"
            record.error = f"Brak wymaganych kolumn w {expected_csv}: {missing}"
            return record
        files_detail: list[dict[str, Any]] = []
        total_rows = 0
        for p in sorted(csv_paths):
            rows = _count_csv_data_rows(p)
            total_rows += rows
            files_detail.append({"filename": _rel_path(root, p), "row_count": rows})
        record.record_count = total_rows
        record.extra = {
            "extracted_dir": _rel_path(root, extract_dir),
            "files_count": len(files_detail),
            "files_detail": files_detail,
        }
        logger.info("%s: OK (%d plików CSV, łącznie %d wierszy).", source.id, len(files_detail), total_rows)
    except Exception as exc:  # noqa: BLE001
        record.status = "failed"
        record.error = str(exc)
        logger.error("%s — błąd: %s", source.id, exc)
    return record


def _wb_fetch_csv_zip(ind_code: str, col_name: str, user_agent: str) -> tuple[pd.DataFrame, set[str] | None]:
    import io

    url = f"https://api.worldbank.org/v2/en/indicator/{ind_code}?downloadformat=csv"
    last_error: Exception | None = None
    for attempt in range(MAX_ATTEMPTS):
        if attempt > 0:
            time.sleep(BACKOFF_SECONDS[min(attempt, len(BACKOFF_SECONDS) - 1)])
        try:
            request = Request(url, headers={"User-Agent": user_agent})
            with urlopen(request, timeout=DOWNLOAD_TIMEOUT) as response:
                raw_bytes = response.read()
            zf = zipfile.ZipFile(io.BytesIO(raw_bytes))
            data_name = next(n for n in zf.namelist() if n.startswith("API_") and n.endswith(".csv"))
            meta_name = next((n for n in zf.namelist() if n.startswith("Metadata_Country_") and n.endswith(".csv")), None)
            valid_iso3: set[str] | None = None
            if meta_name:
                meta_df = pd.read_csv(zf.open(meta_name))
                if "Country Code" in meta_df.columns and "Region" in meta_df.columns:
                    valid_iso3 = set(
                        meta_df.loc[meta_df["Region"].notna() & (meta_df["Region"].astype(str).str.strip() != ""), "Country Code"]
                        .astype(str)
                        .str.strip()
                    )
            wide = pd.read_csv(zf.open(data_name), skiprows=4)
            year_cols = [c for c in wide.columns if str(c).isdigit() and 1960 <= int(c) <= 2025]
            melted = wide.melt(
                id_vars=["Country Code"],
                value_vars=year_cols,
                var_name="year",
                value_name=col_name,
            )
            melted = melted.rename(columns={"Country Code": "country_iso3"})
            melted["year"] = melted["year"].astype(int)
            melted[col_name] = pd.to_numeric(melted[col_name], errors="coerce")
            melted = melted.dropna(subset=[col_name])
            return melted, valid_iso3
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            logger.warning("World Bank bulk CSV próba %d/%d nieudana (%s): %s", attempt + 1, MAX_ATTEMPTS, ind_code, exc)
    raise RuntimeError(f"World Bank API błąd dla {url}: {last_error}")


def _process_world_bank(
    source: AcquisitionSourceConfig,
    config: ProjectConfig,
    user_agent: str,
) -> SourceRecord:
    root = config.project_root
    dest = (root / source.local_path).resolve()
    record = SourceRecord(
        id=source.id,
        status="failed",
        local_path=source.local_path,
        dataset_version=source.dataset_version,
        source_url=source.source_url,
        source_page=source.source_page,
        license=source.license,
    )
    indicators = {
        "NY.GDP.MKTP.CD": "gdp_usd",
        "NY.GDP.PCAP.CD": "gdp_per_capita",
        "NY.GDP.MKTP.KD.ZG": "gdp_growth_pct",
        "SP.POP.TOTL": "population",
        "GB.XPD.RSDV.GD.ZS": "rd_pct_gdp",
    }
    try:
        if _non_empty_file(dest):
            logger.info("Pominięto pobieranie World Bank — istnieje niepusty plik: %s", dest)
            record.status = "skipped_existing"
        else:
            valid_iso3: set[str] | None = None
            merged_frame: pd.DataFrame | None = None
            for ind_code, col_name in indicators.items():
                df_ind, iso_set = _wb_fetch_csv_zip(ind_code, col_name, user_agent)
                if valid_iso3 is None and iso_set:
                    valid_iso3 = iso_set
                if merged_frame is None:
                    merged_frame = df_ind
                else:
                    merged_frame = merged_frame.merge(df_ind, on=["country_iso3", "year"], how="outer")
            assert merged_frame is not None
            if valid_iso3:
                merged_frame = merged_frame[merged_frame["country_iso3"].isin(valid_iso3)].copy()
            for col in ("gdp_usd", "gdp_per_capita", "gdp_growth_pct", "population", "rd_pct_gdp"):
                if col not in merged_frame.columns:
                    merged_frame[col] = pd.NA
            frame = merged_frame[
                ["country_iso3", "year", "gdp_usd", "gdp_per_capita", "gdp_growth_pct", "population", "rd_pct_gdp"]
            ].sort_values(["country_iso3", "year"])
            dest.parent.mkdir(parents=True, exist_ok=True)
            part = dest.with_suffix(".csv.part")
            frame.to_csv(part, index=False)
            os.replace(part, dest)
            record.status = "downloaded"
            record.downloaded_at = _utc_now_iso()
            logger.info("Zapisano World Bank API macro: %s (%d wierszy)", dest, len(frame))

        header = _read_csv_header(dest)
        record.columns_found = header
        missing = _validate_required_columns(header, source.required_columns)
        record.columns_missing = missing
        if missing:
            record.status = "invalid_columns"
            record.error = f"Brak wymaganych kolumn: {missing}"
        else:
            record.record_count = _count_csv_data_rows(dest)
            record.extra["indicators"] = indicators
            logger.info("World Bank: %d wierszy, walidacja kolumn OK.", record.record_count)
    except Exception as exc:  # noqa: BLE001
        record.status = "failed"
        record.error = str(exc)
        logger.error("World Bank — błąd: %s", exc)
    return record


def _process_nato(
    source: AcquisitionSourceConfig,
    config: ProjectConfig,
    user_agent: str,
) -> SourceRecord:
    root = config.project_root
    dest = (root / source.local_path).resolve()
    record = SourceRecord(
        id=source.id,
        status="failed",
        local_path=source.local_path,
        dataset_version=source.dataset_version,
        source_url=source.source_url,
        source_page=source.source_page,
        license=source.license,
    )
    try:
        status, downloaded_at = _download_if_needed(
            source, dest, user_agent=user_agent, magic_check=ZIP_MAGIC
        )
        record.status = status
        record.downloaded_at = downloaded_at
        wb = pd.ExcelFile(dest, engine="openpyxl")
        sheets = list(wb.sheet_names)
        record.extra["sheet_names"] = sheets
        if "Table 2" not in sheets or "Table 3" not in sheets:
            record.status = "invalid_columns"
            record.error = f"Brak oczekiwanych arkuszy Table 2 / Table 3 w {sheets}"
            return record
        df_t2 = pd.read_excel(dest, sheet_name="Table 2", header=None, engine="openpyxl")
        record.record_count = int(df_t2.dropna(how="all").shape[0])
        logger.info("NATO Defence Expenditure: arkusze=%s, wiersze w Table 2=%d", sheets, record.record_count)
    except Exception as exc:  # noqa: BLE001
        record.status = "failed"
        record.error = str(exc)
        logger.error("NATO — błąd: %s", exc)
    return record


def _process_america_defense(
    source: AcquisitionSourceConfig,
    config: ProjectConfig,
    user_agent: str,
) -> SourceRecord:
    root = config.project_root
    dest = (root / source.local_path).resolve()
    record = SourceRecord(
        id=source.id,
        status="failed",
        local_path=source.local_path,
        dataset_version=source.dataset_version,
        source_url=source.source_url,
        source_page=source.source_page,
        license=source.license,
    )
    try:
        status, downloaded_at = _download_if_needed(
            source, dest, user_agent=user_agent, magic_check=None
        )
        record.status = status
        record.downloaded_at = downloaded_at
        header = _read_csv_header(dest)
        record.columns_found = header
        missing = _validate_required_columns(header, source.required_columns)
        record.columns_missing = missing
        if missing:
            record.status = "invalid_columns"
            record.error = f"Brak wymaganych kolumn: {missing}"
        else:
            record.record_count = _count_csv_data_rows(dest)
            logger.info(
                "America Defense Tech: %d wierszy, walidacja kolumn OK.",
                record.record_count,
            )
    except Exception as exc:  # noqa: BLE001
        record.status = "failed"
        record.error = str(exc)
        logger.error("America Defense Tech — błąd: %s", exc)
    return record


def _find_sipri_current_usd_sheet(sheet_names: list[str]) -> str | None:
    lowered = [(name, name.lower()) for name in sheet_names]
    for name, low in lowered:
        if "current" in low and ("us$" in low or "usd" in low or "us $" in low):
            return name
    for name, low in lowered:
        if "current" in low and "us" in low:
            return name
    return None


def _count_sipri_data_rows(xlsx_path: Path, sheet_name: str) -> int:
    frame = pd.read_excel(xlsx_path, sheet_name=sheet_name, header=None, engine="openpyxl")
    if frame.empty:
        return 0
    # Data rows: first column looks like a country/region label (non-null), skip title rows.
    data_rows = 0
    for _, row in frame.iterrows():
        first = row.iloc[0] if len(row) else None
        if first is None or (isinstance(first, float) and pd.isna(first)):
            continue
        text = str(first).strip()
        if not text or text.lower().startswith("sipri"):
            continue
        if text.lower() in ("country", "states", "region"):
            continue
        data_rows += 1
    return data_rows


def _process_sipri(source: AcquisitionSourceConfig, config: ProjectConfig, user_agent: str) -> SourceRecord:
    root = config.project_root
    dest = (root / source.local_path).resolve()
    record = SourceRecord(
        id=source.id,
        status="failed",
        local_path=source.local_path,
        dataset_version=source.dataset_version,
        source_url=source.source_url,
        source_page=source.source_page,
        license=source.license,
    )
    if source.doi:
        record.extra["doi"] = source.doi
    try:
        status, downloaded_at = _download_if_needed(
            source, dest, user_agent=user_agent, magic_check=ZIP_MAGIC
        )
        record.status = status
        record.downloaded_at = downloaded_at
    except RuntimeError as exc:
        err_text = str(exc)
        record.error = err_text
        if "404" in err_text:
            logger.error(
                "SIPRI — plik niedostępny (404). Pobierz ręcznie Excel z %s "
                "i zapisz jako %s.",
                source.source_page,
                source.local_path,
            )
        else:
            logger.error("SIPRI — błąd pobierania: %s", exc)
        return record
    except Exception as exc:  # noqa: BLE001
        record.status = "failed"
        record.error = str(exc)
        logger.error("SIPRI — błąd: %s", exc)
        return record

    try:
        workbook = pd.ExcelFile(dest, engine="openpyxl")
        sheet_names = list(workbook.sheet_names)
        usd_sheet = _find_sipri_current_usd_sheet(sheet_names)
        record.extra["sheet_names"] = sheet_names
        if usd_sheet is None:
            record.status = "invalid_columns"
            record.error = "Nie znaleziono arkusza z bieżącymi wydatkami w USD."
            logger.error("SIPRI — brak rozpoznanego arkusza Current US$ w: %s", sheet_names)
            return record
        row_count = _count_sipri_data_rows(dest, usd_sheet)
        record.record_count = row_count
        record.extra["usd_expenditure_sheet"] = usd_sheet
        record.extra["note"] = (
            "Surowy workbook SIPRI (szeroki format); nie zapisujemy military_spending.csv w tym kroku."
        )
        logger.info(
            "SIPRI: arkusze %s; wiersze danych na '%s': %d",
            sheet_names,
            usd_sheet,
            row_count,
        )
    except Exception as exc:  # noqa: BLE001
        record.status = "failed"
        record.error = f"Walidacja xlsx nieudana: {exc}"
        logger.error("SIPRI — walidacja: %s", exc)
    return record


def _extract_ucdp_csv_if_needed(
    zip_path: Path,
    extract_dir: Path,
    expected_name: str,
) -> Path:
    csv_path = extract_dir / expected_name
    if _non_empty_file(csv_path):
        logger.info("Pominięto rozpakowanie UCDP — istnieje: %s", csv_path)
        return csv_path
    if not _non_empty_file(zip_path):
        raise FileNotFoundError(f"Brak archiwum ZIP: {zip_path}")
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as archive:
        names = archive.namelist()
        target_member = None
        for name in names:
            if name.endswith(expected_name) or Path(name).name == expected_name:
                target_member = name
                break
        if target_member is None:
            raise ValueError(f"W archiwum brak pliku {expected_name}; zawartość: {names[:20]}")
        if csv_path.exists() and csv_path.stat().st_size == 0:
            csv_path.unlink()
        if not _non_empty_file(csv_path):
            logger.info("Rozpakowywanie %s z %s", expected_name, zip_path)
            with archive.open(target_member) as src, csv_path.open("wb") as dst:
                while True:
                    chunk = src.read(1024 * 1024)
                    if not chunk:
                        break
                    dst.write(chunk)
    return csv_path


def _count_large_csv_rows(path: Path) -> tuple[list[str], int]:
    header: list[str] = []
    count = 0
    chunk_size = 100_000
    for chunk in pd.read_csv(path, chunksize=chunk_size, low_memory=False):
        if not header:
            header = [str(c) for c in chunk.columns.tolist()]
        count += len(chunk)
    if not header:
        header = _read_csv_header(path)
        count = _count_csv_data_rows(path)
    return header, count


def _process_ucdp(source: AcquisitionSourceConfig, config: ProjectConfig, user_agent: str) -> SourceRecord:
    root = config.project_root
    zip_dest = (root / source.local_path).resolve()
    extract_dir = (root / (source.extract_dir or "data/raw/ucdp")).resolve()
    expected_csv = source.expected_csv_name or "GEDEvent_v26_1.csv"
    record = SourceRecord(
        id=source.id,
        status="failed",
        local_path=source.local_path,
        dataset_version=source.dataset_version,
        source_url=source.source_url,
        source_page=source.source_page,
        license=source.license,
        extra={"extracted_csv": str(Path(source.extract_dir or "data/raw/ucdp") / expected_csv)},
    )
    try:
        status, downloaded_at = _download_if_needed(
            source, zip_dest, user_agent=user_agent, magic_check=ZIP_MAGIC
        )
        record.status = status
        record.downloaded_at = downloaded_at
        csv_path = _extract_ucdp_csv_if_needed(zip_dest, extract_dir, expected_csv)
        header, row_count = _count_large_csv_rows(csv_path)
        record.columns_found = header
        missing = _validate_required_columns(header, source.required_columns)
        record.columns_missing = missing
        record.record_count = row_count
        record.extra["csv_local_path"] = _rel_path(root, csv_path)
        if missing:
            record.status = "invalid_columns"
            record.error = f"Brak wymaganych kolumn: {missing}"
            logger.error("UCDP GED — brak kolumn: %s", missing)
        else:
            logger.info("UCDP GED: %d wierszy, walidacja kolumn OK.", row_count)
    except Exception as exc:  # noqa: BLE001
        record.status = "failed"
        record.error = str(exc)
        logger.error("UCDP GED — błąd: %s", exc)
    return record


def _process_eurostat(source: AcquisitionSourceConfig, config: ProjectConfig, user_agent: str) -> SourceRecord:
    root = config.project_root
    dest = (root / source.local_path).resolve()
    record = SourceRecord(
        id=source.id,
        status="failed",
        local_path=source.local_path,
        dataset_version=source.dataset_version,
        source_url=source.source_url,
        source_page=source.source_page,
        license=source.license,
    )
    if source.doi:
        record.extra["doi"] = source.doi
    try:
        status, downloaded_at = _download_if_needed(
            source, dest, user_agent=user_agent, magic_check=GZIP_MAGIC
        )
        record.status = status
        record.downloaded_at = downloaded_at
        header, row_count = _count_gzip_csv_data_rows(dest)
        record.columns_found = header
        missing_groups, matched = _validate_column_groups(header, source.required_column_groups)
        record.columns_missing = missing_groups
        record.extra["column_groups_matched"] = matched
        if missing_groups:
            record.status = "invalid_columns"
            record.error = f"Brak grup kolumn: {missing_groups}; nagłówek: {header[:30]}"
            logger.error("Eurostat rd_e_gerdreg — brak grup kolumn: %s", missing_groups)
        else:
            record.record_count = row_count
            logger.info("Eurostat rd_e_gerdreg: %d wierszy, walidacja kolumn OK.", row_count)
    except Exception as exc:  # noqa: BLE001
        record.status = "failed"
        record.error = str(exc)
        logger.error("Eurostat — błąd: %s", exc)
    return record


def _load_metadata(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"sources": {}}
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        return {"sources": {}}
    if "sources" not in data or not isinstance(data["sources"], dict):
        data["sources"] = {}
    return data


def _save_metadata(path: Path, records: list[SourceRecord], existing: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sources_block = existing.get("sources", {})
    if not isinstance(sources_block, dict):
        sources_block = {}
    for rec in records:
        prior = sources_block.get(rec.id, {})
        if not isinstance(prior, dict):
            prior = {}
        updated = {**prior, **rec.to_metadata_entry()}
        sources_block[rec.id] = updated
    existing["sources"] = sources_block
    existing["updated_at"] = _utc_now_iso()
    with path.open("w", encoding="utf-8") as handle:
        json.dump(existing, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def _write_availability_report(path: Path, records: list[SourceRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = [
        "# Raport dostępności danych źródłowych",
        "",
        f"Wygenerowano: {_utc_now_iso()}",
        "",
    ]
    status_labels = {
        "downloaded": "pobrano",
        "skipped_existing": "pominięto (plik już istnieje)",
        "manual_required": "wymagane ręczne uzupełnienie",
        "failed": "niepowodzenie",
        "invalid_columns": "nieprawidłowe kolumny",
    }
    for rec in records:
        label = status_labels.get(rec.status, rec.status)
        lines.append(f"## {rec.id}")
        lines.append("")
        lines.append(f"- **Status:** {label}")
        lines.append(f"- **Ścieżka lokalna:** `{rec.local_path}`")
        lines.append(f"- **Wersja:** {rec.dataset_version}")
        lines.append(f"- **Licencja:** {rec.license}")
        lines.append(f"- **URL źródła:** {rec.source_url or '—'}")
        if rec.downloaded_at:
            lines.append(f"- **Pobrano (UTC):** {rec.downloaded_at}")
        if rec.record_count is not None:
            lines.append(f"- **Liczba rekordów:** {rec.record_count}")
        else:
            lines.append("- **Liczba rekordów:** —")
        if rec.columns_found:
            cols_preview = ", ".join(rec.columns_found[:25])
            if len(rec.columns_found) > 25:
                cols_preview += ", …"
            lines.append(f"- **Kolumny (nagłówek):** {cols_preview}")
        if rec.columns_missing:
            lines.append(f"- **Brakujące kolumny / grupy:** {rec.columns_missing}")
        if rec.error:
            lines.append(f"- **Błąd:** {rec.error}")
        if rec.extra:
            for key, value in rec.extra.items():
                if key in ("manual_files", "sheet_names"):
                    lines.append(f"- **{key}:** `{value}`")
                else:
                    lines.append(f"- **{key}:** {value}")
        lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")


def _log_summary_table(records: list[SourceRecord]) -> None:
    logger.info("=== Podsumowanie pozyskiwania danych ===")
    for rec in records:
        if rec.status == "manual_required":
            col_ok = "—"
        elif rec.columns_missing:
            col_ok = f"BRAK {rec.columns_missing}"
        elif rec.status in ("failed", "invalid_columns"):
            col_ok = "BŁĄD"
        else:
            col_ok = "OK"
        logger.info(
            "| %s | %s | rekordy=%s | kolumny=%s |",
            rec.id,
            rec.status,
            rec.record_count if rec.record_count is not None else "—",
            col_ok,
        )
    manual = [r for r in records if r.id == "kaggle_startup_investments" and r.status == "manual_required"]
    if manual:
        logger.info(
            "Uwaga: plik Kaggle (startup investments) nadal wymaga ręcznego umieszczenia w %s.",
            manual[0].local_path,
        )


def run_download(config: ProjectConfig) -> int:
    """Download automatic sources, update metadata and report; return CLI exit code."""
    acq = config.acquisition
    user_agent = acq.user_agent
    logger.info("=== Etap pobierania danych źródłowych ===")

    by_id = {s.id: s for s in acq.sources}
    handlers = {
        "kaggle_startup_investments": lambda s: _process_kaggle(s, config, user_agent),
        "kaggle_yc_companies": lambda s: _process_kaggle(s, config, user_agent),
        "us_defense_tech_startups": lambda s: _process_america_defense(s, config, user_agent),
        "sipri_milex": lambda s: _process_sipri(s, config, user_agent),
        "nato_def_exp": lambda s: _process_nato(s, config, user_agent),
        "ucdp_ged": lambda s: _process_ucdp(s, config, user_agent),
        "eurostat_rd_e_gerdreg": lambda s: _process_eurostat(s, config, user_agent),
        "world_bank_macro": lambda s: _process_world_bank(s, config, user_agent),
    }

    records: list[SourceRecord] = []
    for source_id, handler in handlers.items():
        source = by_id.get(source_id)
        if source is None:
            raise DataAcquisitionError(
                f"Brak źródła acquisition.sources.{source_id} w config.yaml.",
                exit_code=1,
            )
        logger.info("--- Źródło: %s ---", source_id)
        records.append(handler(source))

    metadata_existing = _load_metadata(acq.metadata_path)
    _save_metadata(acq.metadata_path, records, metadata_existing)
    _write_availability_report(acq.report_path, records)
    _log_summary_table(records)

    failed = [r for r in records if r.automatic_failure()]
    if failed:
        names = ", ".join(r.id for r in failed)
        logger.error("Automatyczne źródła z błędem: %s", names)
        raise DataAcquisitionError(
            f"Pozyskiwanie danych zakończone błędami dla: {names}. "
            f"Szczegóły: {acq.report_path}",
            exit_code=1,
        )

    logger.info("Etap pobierania zakończony powodzeniem (źródła automatyczne OK).")
    return 0