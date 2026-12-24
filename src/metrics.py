"""Single source of truth for unit-economics formulas, constants, and DB config.

Every Python module, SQL view, Pytest check, and Power BI DAX measure enforces
the exact financial definitions in docs/PROJECT_SPEC.md (Section 5).
"""

from __future__ import annotations

from pathlib import Path
from typing import Final
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Project-wide constants
# ---------------------------------------------------------------------------
RANDOM_SEED: Final[int] = 42
DATE_START: Final[str] = "2025-01-01"
DATE_END: Final[str] = "2025-12-31"

VALID_CATEGORIES: Final[tuple[str, ...]] = (
    "Hoodies",
    "Graphic Tees",
    "Tote Bags",
    "Sweatshirts",
)

VALID_CHANNELS: Final[tuple[str, ...]] = (
    "Meta Ads",
    "Google Ads",
    "Organic Social",
    "Email/Referral",
)

MARGIN_LOW_THRESHOLD: Final[float] = 0.0
MARGIN_HEALTHY_THRESHOLD: Final[float] = 0.15
ANOMALY_Z_THRESHOLD: Final[float] = -2.0
CRITICAL_Z_THRESHOLD: Final[float] = -2.5

STATUS_LOSS_MAKING: Final[str] = "Loss-Making"
STATUS_LOW_MARGIN: Final[str] = "Low Margin (<15%)"
STATUS_HEALTHY: Final[str] = "Healthy"

LOCAL_DB_HOSTS: Final[frozenset[str]] = frozenset({"localhost", "127.0.0.1", "::1"})

REQUIRED_ORDER_FINANCIAL_INPUTS: Final[tuple[str, ...]] = (
    "quantity",
    "list_price",
    "discount_amount",
    "base_cogs",
    "print_cost",
    "packaging_cost",
    "shipping_charged",
    "actual_shipping_cost",
    "platform_fee_pct",
    "is_returned",
    "return_shipping_cost",
)


# ---------------------------------------------------------------------------
# Path & database helpers
# ---------------------------------------------------------------------------
def get_repo_root() -> Path:
    """Return the repository root directory regardless of current working dir."""
    return Path(__file__).resolve().parent.parent


def mask_database_url(url: str) -> str:
    """Return a sanitized version of a PostgreSQL URL safe for logging."""
    parts = urlsplit(url)
    host = parts.hostname or "<unknown-host>"
    port = f":{parts.port}" if parts.port else ""
    db_name = parts.path.lstrip("/") or "<default>"
    return f"{parts.scheme}://***@{host}{port}/{db_name}"


def normalize_database_url(raw_url: str, require_ssl_remote: bool = True) -> str:
    """Normalize a PostgreSQL URL for SQLAlchemy 2.x + psycopg2 and SSL safety.

    - Rewrites legacy ``postgres://`` and ``postgresql://`` schemes to
      ``postgresql+psycopg2://`` as required by SQLAlchemy 2.0.
    - Adds ``sslmode=require`` for non-local hosts (e.g., Neon, Supabase)
      unless an explicit ``sslmode`` query parameter is already present.
    """
    if not raw_url or not raw_url.strip():
        raise ValueError("DATABASE_URL is empty or whitespace.")

    url = raw_url.strip()
    if url.startswith("postgres://"):
        url = "postgresql+psycopg2://" + url[len("postgres://") :]
    elif url.startswith("postgresql://"):
        url = "postgresql+psycopg2://" + url[len("postgresql://") :]
    elif not url.startswith("postgresql+psycopg2://"):
        raise ValueError(
            f"Unsupported database scheme in URL ({urlsplit(url).scheme!r}); "
            "expected postgres://, postgresql://, or postgresql+psycopg2://."
        )

    parts = urlsplit(url)
    query_params = dict(parse_qsl(parts.query, keep_blank_values=True))
    host = (parts.hostname or "").lower()

    if require_ssl_remote and host not in LOCAL_DB_HOSTS and "sslmode" not in query_params:
        query_params["sslmode"] = "require"

    return urlunsplit(
        (parts.scheme, parts.netloc, parts.path, urlencode(query_params), parts.fragment)
    )


# ---------------------------------------------------------------------------
# Single-source-of-truth financial formulas
# ---------------------------------------------------------------------------
def classify_margin_status(
    margin_pct: float | None,
    contribution_margin: float,
) -> str:
    """Classify a single SKU, day, or order line into its margin tier.

    When ``net_revenue == 0`` (e.g., 100% returned), ``margin_pct`` is
    ``None``/``NaN``; if ``contribution_margin < 0`` it is explicitly mapped
    to ``'Loss-Making'`` rather than defaulting to ``'Healthy'``.
    """
    if margin_pct is None or (isinstance(margin_pct, (float, np.floating)) and np.isnan(margin_pct)):
        if contribution_margin < MARGIN_LOW_THRESHOLD:
            return STATUS_LOSS_MAKING
        return STATUS_LOW_MARGIN

    if margin_pct < MARGIN_LOW_THRESHOLD:
        return STATUS_LOSS_MAKING
    if margin_pct < MARGIN_HEALTHY_THRESHOLD:
        return STATUS_LOW_MARGIN
    return STATUS_HEALTHY


def classify_margin_status_series(
    margin_pct: pd.Series,
    contribution_margin: pd.Series,
) -> pd.Series:
    """Vectorized margin tier classification matching SQL CASE logic exactly."""
    pct = pd.to_numeric(margin_pct, errors="coerce")
    cm = pd.to_numeric(contribution_margin, errors="coerce")

    is_missing_pct = pct.isna()
    conditions = [
        (pct < MARGIN_LOW_THRESHOLD) | (is_missing_pct & (cm < MARGIN_LOW_THRESHOLD)),
        is_missing_pct & (cm >= MARGIN_LOW_THRESHOLD),
        pct < MARGIN_HEALTHY_THRESHOLD,
    ]
    choices = [
        STATUS_LOSS_MAKING,
        STATUS_LOW_MARGIN,
        STATUS_LOW_MARGIN,
    ]
    return pd.Series(
        np.select(conditions, choices, default=STATUS_HEALTHY),
        index=margin_pct.index,
        dtype="object",
    )


def compute_order_financials(df: pd.DataFrame) -> pd.DataFrame:
    """Compute all Section 5 unit-economics columns without mutating ``df``.

    Key print-on-demand (POD) invariants:
    - Custom garments cannot be resold on return, so ``total_cogs`` is incurred
      even when ``is_returned`` is True.
    - ``platform_fee`` is calculated on pre-return discounted revenue
      (``order_revenue_after_discount``).
    - ``contribution_margin_pct`` is ``NaN`` (not ``inf`` or ``0``) whenever
      ``net_revenue == 0``.
    """
    missing = [col for col in REQUIRED_ORDER_FINANCIAL_INPUTS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required financial input columns: {missing}")

    out = df.copy()

    quantity = out["quantity"].astype(float)
    list_price = out["list_price"].astype(float)
    discount_amount = out["discount_amount"].astype(float)
    base_cogs = out["base_cogs"].astype(float)
    print_cost = out["print_cost"].astype(float)
    packaging_cost = out["packaging_cost"].astype(float)
    shipping_charged = out["shipping_charged"].astype(float)
    actual_shipping_cost = out["actual_shipping_cost"].astype(float)
    platform_fee_pct = out["platform_fee_pct"].astype(float)
    return_shipping_cost = out["return_shipping_cost"].astype(float)
    is_returned = out["is_returned"].astype(bool)

    gross_revenue = quantity * list_price
    order_revenue_after_discount = gross_revenue - discount_amount
    net_revenue = np.where(is_returned, 0.0, order_revenue_after_discount)
    total_cogs = quantity * (base_cogs + print_cost + packaging_cost)
    net_fulfillment_cost = (actual_shipping_cost - shipping_charged) + np.where(
        is_returned, return_shipping_cost, 0.0
    )
    platform_fee = order_revenue_after_discount * platform_fee_pct
    contribution_margin = net_revenue - total_cogs - net_fulfillment_cost - platform_fee

    with np.errstate(divide="ignore", invalid="ignore"):
        contribution_margin_pct = np.where(
            np.abs(net_revenue) > 1e-12,
            contribution_margin / net_revenue,
            np.nan,
        )

    out["gross_revenue"] = np.round(gross_revenue, 2)
    out["order_revenue_after_discount"] = np.round(order_revenue_after_discount, 2)
    out["net_revenue"] = np.round(net_revenue, 2)
    out["total_cogs"] = np.round(total_cogs, 2)
    out["net_fulfillment_cost"] = np.round(net_fulfillment_cost, 2)
    out["platform_fee"] = np.round(platform_fee, 2)
    out["contribution_margin"] = np.round(contribution_margin, 2)
    out["contribution_margin_pct"] = np.round(contribution_margin_pct, 6)
    out["margin_status"] = classify_margin_status_series(
        out["contribution_margin_pct"],
        out["contribution_margin"],
    )

    return out
