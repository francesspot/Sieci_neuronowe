"""Parse messy ADT funding strings into numeric USD fields (no zero-filling)."""

from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd

_DOLLAR_RE = re.compile(
    r"(?P<approx>~)?(?P<bound>[<>])?\s*\$\s*(?P<num>[\d,]+(?:\.\d+)?)\s*(?P<suffix>[KMB])?\s*(?P<plus>\+)?",
    re.IGNORECASE,
)
_YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")
_MISSING_PHRASES = frozenset(
    {
        "",
        "bootstrapped",
        "undisclosed",
        "n/d",
        "n/a",
        "na",
    }
)


@dataclass(frozen=True)
class ParsedAmount:
    amount_usd: float | None
    lower_bound_usd: float | None
    upper_bound_usd: float | None
    funding_is_approximate: int
    amount_missing: int


def _scale_magnitude(num: float, suffix: str | None) -> float:
    if not suffix:
        return num
    s = suffix.upper()
    if s == "K":
        return num * 1_000.0
    if s == "M":
        return num * 1_000_000.0
    if s == "B":
        return num * 1_000_000_000.0
    return num


def _is_missing_text(raw: str) -> bool:
    cleaned = raw.strip().lower()
    if cleaned in _MISSING_PHRASES:
        return True
    if "undisclosed" in cleaned and "$" not in cleaned:
        return True
    return False


def parse_funding_text(value: object) -> ParsedAmount:
    """Parse total_funding-style strings."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ParsedAmount(None, None, None, 0, 1)
    raw = str(value).strip()
    if _is_missing_text(raw):
        return ParsedAmount(None, None, None, 0, 1)

    match = _DOLLAR_RE.search(raw)
    if not match:
        return ParsedAmount(None, None, None, 0, 1)

    num = float(match.group("num").replace(",", ""))
    amount = _scale_magnitude(num, match.group("suffix"))
    approx = 1 if match.group("approx") else 0
    bound = match.group("bound")
    plus = bool(match.group("plus"))

    lower: float | None = None
    upper: float | None = None
    point: float | None = None

    if plus and not bound:
        lower = amount
    elif bound == ">":
        lower = amount
    elif bound == "<":
        upper = amount
    elif approx:
        point = amount
    else:
        point = amount

    missing = 1 if point is None and lower is None and upper is None else 0
    return ParsedAmount(point, lower, upper, approx, missing)


def _extract_round_amount_token(last_round: str) -> str | None:
    parts = [p.strip() for p in last_round.split(",")]
    for part in parts:
        if "$" in part:
            return part
        low = part.lower()
        if low in {"n/d", "undisclosed", "n/a"}:
            return part
    return None


def parse_last_round(value: object) -> tuple[float | None, float | None, float | None, int, int, int | None]:
    """
    Returns round_amount_usd, round_lower_bound_usd, round_upper_bound_usd,
    round_is_approximate, round_amount_missing, round_year.
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None, None, None, 0, 1, None
    raw = str(value).strip()
    if not raw:
        return None, None, None, 0, 1, None

    year_match = _YEAR_RE.search(raw)
    round_year: int | None = int(year_match.group(0)) if year_match else None

    amount_token = _extract_round_amount_token(raw)
    if amount_token is None:
        return None, None, None, 0, 1, round_year

    parsed = parse_funding_text(amount_token)
    return (
        parsed.amount_usd,
        parsed.lower_bound_usd,
        parsed.upper_bound_usd,
        parsed.funding_is_approximate,
        parsed.amount_missing,
        round_year,
    )


def parse_founded_year(value: object) -> int | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip()
    if not text:
        return None
    match = _YEAR_RE.search(text)
    if match:
        return int(match.group(0))
    if text.isdigit() and len(text) == 4:
        return int(text)
    return None