"""Centralized ECB INR-to-EUR currency configuration, conversion, and display formatting.

All user-facing monetary values in the Phase 09 Streamlit presentation application are
converted strictly at the presentation/reporting boundary using the single central exchange
rate defined in this module. Underlying datasets, model artifacts, and internal model
inference remain strictly in Indian Rupees (INR).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CurrencyDisplayConfig:
    """Immutable central exchange-rate and display-currency specification."""

    base_currency: str = "INR"
    display_currency: str = "EUR"
    currency_symbol: str = "\u20ac"
    inr_per_eur: float = 100.427
    source: str = "European Central Bank (ECB) reference rate"
    effective_date: str = "4 December 2026"
    iso_date: str = "2026-12-04"

    @property
    def rate_label(self) -> str:
        """Human-readable 1 EUR = X INR label."""
        return f"1 {self.display_currency} = {self.inr_per_eur:.3f} {self.base_currency}"

    @property
    def disclosure_text(self) -> str:
        """Short audit disclosure of exchange rate, source, and effective date."""
        return f"Exchange rate: {self.rate_label} ({self.source}, dated {self.effective_date})."

    @property
    def indian_market_caveat(self) -> str:
        """Explicit methodological caveat about historical Indian INR dataset origins."""
        return (
            "Displayed EUR prices and monetary error metrics are converted estimates of "
            "historical Indian used-car listings originally recorded as selling_price in INR, "
            "and do not represent native European used-car market prices."
        )


CURRENCY_CONFIG = CurrencyDisplayConfig()
EUR_INR_RATE: float = CURRENCY_CONFIG.inr_per_eur
EXCHANGE_RATE_SOURCE: str = CURRENCY_CONFIG.source
EXCHANGE_RATE_DATE: str = CURRENCY_CONFIG.effective_date
EXCHANGE_RATE_ISO_DATE: str = CURRENCY_CONFIG.iso_date
EXCHANGE_RATE_DISCLOSURE: str = CURRENCY_CONFIG.disclosure_text
INDIAN_MARKET_ORIGIN_NOTE: str = CURRENCY_CONFIG.indian_market_caveat


def _validate_finite_amount(amount: float | int, *, context: str) -> float:
    """Validate that a monetary value is a finite real number (rejecting booleans/NaN/Inf)."""
    if isinstance(amount, bool):
        raise ValueError(f"Boolean value cannot be used as {context}.")
    try:
        value = float(amount)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Non-numeric value for {context}: {amount!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"Non-finite value for {context}: {amount!r}")
    return value


def convert_inr_to_eur(
    inr_price: float | int,
    *,
    rate: float | None = None,
) -> float:
    """Convert an INR amount to EUR using ``eur_price = inr_price / 100.427``.

    Preserves zero and negative numbers accurately without ``-0.0`` sign artifacts.
    """
    value = _validate_finite_amount(inr_price, context="INR amount")
    fx_rate = (
        CURRENCY_CONFIG.inr_per_eur
        if rate is None
        else _validate_finite_amount(rate, context="exchange rate")
    )
    if fx_rate <= 0.0:
        raise ValueError(f"Exchange rate must be strictly positive, got {fx_rate!r}.")
    converted = value / fx_rate
    return 0.0 if converted == 0.0 else float(converted)


def convert_eur_to_inr(
    eur_price: float | int,
    *,
    rate: float | None = None,
) -> float:
    """Convert a EUR user input to INR using ``inr_price = eur_price * 100.427``."""
    value = _validate_finite_amount(eur_price, context="EUR amount")
    fx_rate = (
        CURRENCY_CONFIG.inr_per_eur
        if rate is None
        else _validate_finite_amount(rate, context="exchange rate")
    )
    if fx_rate <= 0.0:
        raise ValueError(f"Exchange rate must be strictly positive, got {fx_rate!r}.")
    converted = value * fx_rate
    return 0.0 if converted == 0.0 else float(converted)


def convert_inr_series_to_eur(series: pd.Series) -> pd.Series:
    """Convert a pandas numeric Series from INR to EUR, preserving NaNs cleanly.

    Raises:
        ValueError: If the series contains boolean dtype or +/-Inf values.
    """
    if pd.api.types.is_bool_dtype(series):
        raise ValueError("Boolean series cannot be converted from INR to EUR.")
    numeric = pd.to_numeric(series, errors="raise").astype(np.float64)
    if np.isinf(numeric.to_numpy(dtype=np.float64, na_value=0.0)).any():
        raise ValueError("Series contains infinite values that cannot be converted to EUR.")
    converted = numeric / CURRENCY_CONFIG.inr_per_eur
    # Normalize any -0.0 entries cleanly to +0.0 while keeping NaNs intact
    return converted.where(converted != 0.0, 0.0)


def convert_inr_columns_to_eur(
    df: pd.DataFrame,
    column_mapping: Mapping[str, str],
    *,
    drop_source: bool = False,
) -> pd.DataFrame:
    """Return a copy of ``df`` with specified INR columns converted once to EUR columns."""
    missing = [src for src in column_mapping if src not in df.columns]
    if missing:
        raise KeyError(f"Missing INR source column(s) for EUR conversion: {missing}")

    out = df.copy()
    for src_col, dst_col in column_mapping.items():
        if src_col == dst_col and drop_source:
            raise ValueError("Cannot drop_source when source and destination column names match.")
        out[dst_col] = convert_inr_series_to_eur(out[src_col])
    if drop_source:
        cols_to_drop = [src for src in column_mapping if src not in column_mapping.values()]
        out = out.drop(columns=cols_to_drop)
    return out


def format_eur(
    amount_eur: float | int,
    *,
    decimals: int = 2,
    include_symbol: bool = True,
) -> str:
    """Format a finite numeric EUR amount (e.g. ``€5,536.36`` or ``€898``)."""
    value = _validate_finite_amount(amount_eur, context="EUR amount")
    if decimals < 0:
        raise ValueError(f"decimals must be >= 0, got {decimals}")

    prefix = CURRENCY_CONFIG.currency_symbol if include_symbol else ""
    abs_val = abs(value)
    if decimals == 0:
        rounded_int = int(round(abs_val))
        is_zero = rounded_int == 0
        formatted_num = f"{rounded_int:,}"
    else:
        fixed = f"{abs_val:,.{decimals}f}"
        is_zero = float(fixed.replace(",", "")) == 0.0
        formatted_num = fixed

    sign = "-" if (value < 0 and not is_zero) else ""
    return f"{sign}{prefix}{formatted_num}"


def format_eur_compact(
    amount_eur: float | int,
    *,
    include_symbol: bool = True,
) -> str:
    """Format EUR magnitude compactly (e.g. ``€5.54k``, ``€393.32k``, ``€1.25M``)."""
    value = _validate_finite_amount(amount_eur, context="EUR amount")
    prefix = CURRENCY_CONFIG.currency_symbol if include_symbol else ""
    abs_val = abs(value)
    sign = "-" if value < 0 and abs_val >= 0.5 else ""

    if abs_val >= 1_000_000:
        return f"{sign}{prefix}{abs_val / 1_000_000:.2f}M"
    if abs_val >= 1_000:
        return f"{sign}{prefix}{abs_val / 1_000:.2f}k"
    return format_eur(value, decimals=0, include_symbol=include_symbol)


def format_inr_as_eur(
    amount_inr: float | int,
    *,
    decimals: int = 2,
    include_symbol: bool = True,
) -> str:
    """Convert an INR value once at the display boundary and format it in EUR."""
    return format_eur(
        convert_inr_to_eur(amount_inr),
        decimals=decimals,
        include_symbol=include_symbol,
    )


def format_inr_as_eur_compact(
    amount_inr: float | int,
    *,
    include_symbol: bool = True,
) -> str:
    """Convert an INR value once at the display boundary and format compactly in EUR."""
    return format_eur_compact(
        convert_inr_to_eur(amount_inr),
        include_symbol=include_symbol,
    )
