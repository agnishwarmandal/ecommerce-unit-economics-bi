"""Idempotent ETL pipeline with automated Data Quality gates.

Reads raw synthetic CSVs from ``data/raw/``, enforces data quality invariants,
computes single-source-of-truth unit-economics fields via ``src.metrics``,
exports cleaned Parquet + CSV snapshots to ``data/processed/`` for offline use,
and—unless ``--local-only`` is set—applies ``sql/schema.sql``, performs
transactional PostgreSQL upserts (Neon/Supabase SSL-ready), and executes
``sql/kpi_views.sql``.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psycopg2
from dotenv import load_dotenv
from psycopg2.extras import execute_values

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.metrics import (
    DATE_END,
    DATE_START,
    VALID_CATEGORIES,
    VALID_CHANNELS,
    compute_order_financials,
    get_repo_root,
    mask_database_url,
    normalize_database_url,
)

LOGGER = logging.getLogger("etl_pipeline")


class DataQualityError(ValueError):
    """Raised when one or more automated ETL data quality checks fail."""


# ---------------------------------------------------------------------------
# Extract
# ---------------------------------------------------------------------------
def extract_raw_data(raw_dir: Path) -> dict[str, pd.DataFrame]:
    """Load the 5 expected raw CSV tables from ``raw_dir``."""
    expected_files = {
        "dim_supplier": "dim_supplier.csv",
        "dim_sku": "dim_sku.csv",
        "dim_customer": "dim_customer.csv",
        "fact_orders": "fact_orders.csv",
        "fact_ad_spend": "fact_ad_spend.csv",
    }
    tables: dict[str, pd.DataFrame] = {}
    for table_name, filename in expected_files.items():
        path = raw_dir / filename
        if not path.exists():
            raise FileNotFoundError(
                f"Missing raw input file: {path}. Run `python src/generate_data.py` first."
            )
        tables[table_name] = pd.read_csv(path)
        LOGGER.info("Extracted %s: %d rows from %s", table_name, len(tables[table_name]), path.name)
    return tables


# ---------------------------------------------------------------------------
# Date Dimension Builder
# ---------------------------------------------------------------------------
def build_dim_date(start_date: str = DATE_START, end_date: str = DATE_END) -> pd.DataFrame:
    """Build a continuous calendar spine dimension (grain: 1 row per day)."""
    dates = pd.date_range(start_date, end_date, freq="D")
    return pd.DataFrame(
        {
            "date_key": dates.strftime("%Y%m%d").astype(int),
            "full_date": dates.strftime("%Y-%m-%d"),
            "year": dates.year.astype(int),
            "quarter": dates.quarter.astype(int),
            "month": dates.month.astype(int),
            "month_name": dates.strftime("%B"),
            "week_of_year": dates.isocalendar().week.astype(int).to_numpy(),
            "is_weekend": (dates.dayofweek >= 5).astype(bool),
        }
    )


# ---------------------------------------------------------------------------
# Automated Data Quality Gates
# ---------------------------------------------------------------------------
def _require_non_null(df: pd.DataFrame, cols: list[str], table_name: str, errors: list[str]) -> None:
    for col in cols:
        if col not in df.columns:
            errors.append(f"{table_name}: missing required column '{col}'.")
            continue
        null_count = int(df[col].isna().sum())
        if null_count > 0:
            errors.append(f"{table_name}.{col}: contains {null_count} NULL values.")


def _require_unique_pk(df: pd.DataFrame, pk_cols: list[str], table_name: str, errors: list[str]) -> None:
    if any(c not in df.columns for c in pk_cols):
        return
    dup_count = int(df.duplicated(subset=pk_cols).sum())
    if dup_count > 0:
        errors.append(f"{table_name}: contains {dup_count} duplicate key rows on {pk_cols}.")


def run_data_quality_gates(tables: dict[str, pd.DataFrame]) -> None:
    """Validate PK uniqueness, nulls, domains, referential integrity, and dates.

    Raises:
        DataQualityError: Aggregating every failed check in one message.
    """
    errors: list[str] = []

    suppliers = tables["dim_supplier"]
    skus = tables["dim_sku"]
    customers = tables["dim_customer"]
    orders = tables["fact_orders"]
    ad_spend = tables["fact_ad_spend"]

    # 1. Non-null critical fields
    _require_non_null(
        suppliers,
        ["supplier_id", "supplier_name", "region", "sla_target_days", "shipping_surcharge_base"],
        "dim_supplier",
        errors,
    )
    _require_non_null(
        skus,
        ["sku_id", "sku_name", "category", "list_price", "base_cogs", "print_cost", "packaging_cost", "supplier_id"],
        "dim_sku",
        errors,
    )
    _require_non_null(
        customers,
        ["customer_id", "signup_date", "acquisition_channel", "country"],
        "dim_customer",
        errors,
    )
    _require_non_null(
        orders,
        [
            "order_line_id",
            "order_id",
            "order_date",
            "customer_id",
            "sku_id",
            "supplier_id",
            "quantity",
            "discount_amount",
            "shipping_charged",
            "actual_shipping_cost",
            "platform_fee_pct",
            "is_returned",
            "return_shipping_cost",
            "actual_fulfillment_days",
        ],
        "fact_orders",
        errors,
    )
    _require_non_null(
        ad_spend,
        ["spend_id", "spend_date", "acquisition_channel", "ad_spend", "impressions", "clicks"],
        "fact_ad_spend",
        errors,
    )

    # 2. Primary-key & natural-key uniqueness
    _require_unique_pk(suppliers, ["supplier_id"], "dim_supplier", errors)
    _require_unique_pk(skus, ["sku_id"], "dim_sku", errors)
    _require_unique_pk(customers, ["customer_id"], "dim_customer", errors)
    _require_unique_pk(orders, ["order_line_id"], "fact_orders", errors)
    _require_unique_pk(ad_spend, ["spend_id"], "fact_ad_spend", errors)
    _require_unique_pk(ad_spend, ["spend_date", "acquisition_channel"], "fact_ad_spend", errors)

    # 3. Domain & numerical range checks
    if "list_price" in skus.columns and (skus["list_price"] <= 0).any():
        errors.append("dim_sku.list_price: contains non-positive values.")
    if "category" in skus.columns:
        bad_cats = set(skus["category"].dropna().unique()) - set(VALID_CATEGORIES)
        if bad_cats:
            errors.append(f"dim_sku.category: unexpected categories {sorted(bad_cats)}.")
    if "acquisition_channel" in customers.columns:
        bad_ch = set(customers["acquisition_channel"].dropna().unique()) - set(VALID_CHANNELS)
        if bad_ch:
            errors.append(f"dim_customer.acquisition_channel: unexpected channels {sorted(bad_ch)}.")
    if "quantity" in orders.columns and (orders["quantity"] <= 0).any():
        errors.append("fact_orders.quantity: contains values <= 0.")
    if "discount_amount" in orders.columns and (orders["discount_amount"] < 0).any():
        errors.append("fact_orders.discount_amount: contains negative values.")
    if "platform_fee_pct" in orders.columns and (
        (orders["platform_fee_pct"] < 0) | (orders["platform_fee_pct"] > 0.50)
    ).any():
        errors.append("fact_orders.platform_fee_pct: outside [0, 0.50].")
    if "ad_spend" in ad_spend.columns and (ad_spend["ad_spend"] < 0).any():
        errors.append("fact_ad_spend.ad_spend: contains negative values.")
    if {"clicks", "impressions"}.issubset(ad_spend.columns) and (
        ad_spend["clicks"] > ad_spend["impressions"]
    ).any():
        errors.append("fact_ad_spend: contains rows where clicks > impressions.")

    # 4. Referential integrity checks
    sup_ids = set(suppliers["supplier_id"].dropna())
    sku_ids = set(skus["sku_id"].dropna())
    cust_ids = set(customers["customer_id"].dropna())

    bad_sku_sup = set(skus["supplier_id"].dropna()) - sup_ids
    if bad_sku_sup:
        errors.append(f"dim_sku.supplier_id: orphan FK values {sorted(bad_sku_sup)[:5]}.")
    bad_ord_sup = set(orders["supplier_id"].dropna()) - sup_ids
    if bad_ord_sup:
        errors.append(f"fact_orders.supplier_id: orphan FK values {sorted(bad_ord_sup)[:5]}.")
    bad_ord_sku = set(orders["sku_id"].dropna()) - sku_ids
    if bad_ord_sku:
        errors.append(f"fact_orders.sku_id: orphan FK values {sorted(bad_ord_sku)[:5]}.")
    bad_ord_cust = set(orders["customer_id"].dropna()) - cust_ids
    if bad_ord_cust:
        errors.append(f"fact_orders.customer_id: orphan FK values {sorted(bad_ord_cust)[:5]}.")

    # 5. Temporal integrity & discount <= gross_revenue check
    if {"order_date", "customer_id"}.issubset(orders.columns) and {
        "signup_date",
        "customer_id",
    }.issubset(customers.columns):
        merged_dates = orders[["order_line_id", "customer_id", "order_date"]].merge(
            customers[["customer_id", "signup_date"]],
            on="customer_id",
            how="inner",
        )
        od = pd.to_datetime(merged_dates["order_date"], errors="coerce")
        sd = pd.to_datetime(merged_dates["signup_date"], errors="coerce")
        pre_signup = int((od < sd).sum())
        if pre_signup > 0:
            errors.append(f"fact_orders: {pre_signup} rows have order_date < signup_date.")

    if {"sku_id", "quantity", "discount_amount"}.issubset(orders.columns) and {
        "sku_id",
        "list_price",
    }.issubset(skus.columns):
        merged_rev = orders[["sku_id", "quantity", "discount_amount"]].merge(
            skus[["sku_id", "list_price"]], on="sku_id", how="inner"
        )
        gross = merged_rev["quantity"] * merged_rev["list_price"]
        if (merged_rev["discount_amount"] > gross + 1e-6).any():
            errors.append("fact_orders: discount_amount exceeds gross_revenue on one or more rows.")

    if errors:
        bullet_list = "\n  - ".join(errors)
        raise DataQualityError(f"Data Quality Gates FAILED ({len(errors)} issue(s)):\n  - {bullet_list}")

    LOGGER.info("All Data Quality Gates PASSED.")


# ---------------------------------------------------------------------------
# Transform
# ---------------------------------------------------------------------------
def _to_strict_bool(series: pd.Series) -> pd.Series:
    """Parse boolean strings/ints/bools strictly without treating 'False' as True."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype(bool)
    mapping = {"true": True, "1": True, "yes": True, "false": False, "0": False, "no": False}
    return series.astype(str).str.strip().str.lower().map(mapping).astype(bool)


def transform_tables(raw: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Build Star Schema tables with exact Section 5 derived financial metrics."""
    dim_supplier = raw["dim_supplier"].copy()
    dim_sku = raw["dim_sku"].copy()
    dim_customer = raw["dim_customer"].copy()
    dim_customer["signup_date"] = pd.to_datetime(dim_customer["signup_date"]).dt.strftime("%Y-%m-%d")

    fact_ad_spend = raw["fact_ad_spend"].copy()
    fact_ad_spend["spend_date"] = pd.to_datetime(fact_ad_spend["spend_date"]).dt.strftime("%Y-%m-%d")

    orders = raw["fact_orders"].copy()
    orders["order_date"] = pd.to_datetime(orders["order_date"]).dt.strftime("%Y-%m-%d")
    orders["is_returned"] = _to_strict_bool(orders["is_returned"])

    # Snapshot SKU cost components onto fact_orders and compute unit economics
    sku_costs = dim_sku[["sku_id", "list_price", "base_cogs", "print_cost", "packaging_cost"]]
    orders = orders.merge(sku_costs, on="sku_id", how="left", validate="many_to_one")
    fact_orders = compute_order_financials(orders)

    # Guard against accidental infinite values in any numeric column
    numeric_cols = fact_orders.select_dtypes(include=[np.number]).columns
    if np.isinf(fact_orders[numeric_cols].to_numpy()).any():
        raise DataQualityError("Infinite values detected in transformed fact_orders financials.")

    # Align date spine to full 2025 calendar plus any min/max date observed in source
    min_date = min(DATE_START, dim_customer["signup_date"].min(), fact_orders["order_date"].min(), fact_ad_spend["spend_date"].min())
    max_date = max(DATE_END, dim_customer["signup_date"].max(), fact_orders["order_date"].max(), fact_ad_spend["spend_date"].max())
    dim_date = build_dim_date(min_date, max_date)

    # Enforce canonical column ordering matching sql/schema.sql
    fact_orders_cols = [
        "order_line_id",
        "order_id",
        "order_date",
        "customer_id",
        "sku_id",
        "supplier_id",
        "quantity",
        "discount_amount",
        "shipping_charged",
        "actual_shipping_cost",
        "platform_fee_pct",
        "is_returned",
        "return_shipping_cost",
        "actual_fulfillment_days",
        "list_price",
        "base_cogs",
        "print_cost",
        "packaging_cost",
        "gross_revenue",
        "order_revenue_after_discount",
        "net_revenue",
        "total_cogs",
        "net_fulfillment_cost",
        "platform_fee",
        "contribution_margin",
        "contribution_margin_pct",
        "margin_status",
    ]
    fact_orders = fact_orders[fact_orders_cols]

    return {
        "dim_date": dim_date,
        "dim_supplier": dim_supplier,
        "dim_sku": dim_sku,
        "dim_customer": dim_customer,
        "fact_orders": fact_orders,
        "fact_ad_spend": fact_ad_spend,
    }


# ---------------------------------------------------------------------------
# Offline Processed Exports (Parquet + CSV)
# ---------------------------------------------------------------------------
def save_processed_outputs(tables: dict[str, pd.DataFrame], processed_dir: Path) -> None:
    """Persist cleaned Star Schema tables as Parquet and CSV for offline fallback."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        parquet_path = processed_dir / f"{name}.parquet"
        csv_path = processed_dir / f"{name}.csv"
        df.to_parquet(parquet_path, index=False, engine="pyarrow")
        df.to_csv(csv_path, index=False, lineterminator="\n")
        LOGGER.info("Saved processed %s (%d rows -> .parquet + .csv)", name, len(df))


# ---------------------------------------------------------------------------
# PostgreSQL Idempotent Upsert Loader (Neon / Supabase SSL-ready)
# ---------------------------------------------------------------------------
def _df_to_sql_tuples(df: pd.DataFrame) -> list[tuple[Any, ...]]:
    """Convert DataFrame rows into psycopg2-safe tuples (NaN/NA -> SQL NULL)."""
    rows: list[tuple[Any, ...]] = []
    cols = list(df.columns)
    for rec in df.itertuples(index=False, name=None):
        converted = []
        for val in rec:
            if val is None or (isinstance(val, (float, np.floating)) and np.isnan(val)):
                converted.append(None)
            elif pd.isna(val):
                converted.append(None)
            elif isinstance(val, np.bool_):
                converted.append(bool(val))
            elif isinstance(val, np.integer):
                converted.append(int(val))
            elif isinstance(val, np.floating):
                converted.append(float(val))
            else:
                converted.append(val)
        rows.append(tuple(converted))
    _ = cols  # readability marker
    return rows


def _upsert_table(
    cur: psycopg2.extensions.cursor,
    table_name: str,
    df: pd.DataFrame,
    pk_col: str,
    page_size: int = 2000,
) -> None:
    """Perform transactional idempotent INSERT ... ON CONFLICT DO UPDATE."""
    cols = list(df.columns)
    col_list = ", ".join(cols)
    update_cols = [c for c in cols if c != pk_col]
    update_clause = ", ".join(f"{c} = EXCLUDED.{c}" for c in update_cols)
    sql = (
        f"INSERT INTO {table_name} ({col_list}) VALUES %s "
        f"ON CONFLICT ({pk_col}) DO UPDATE SET {update_clause}"
    )
    tuples = _df_to_sql_tuples(df)
    execute_values(cur, sql, tuples, page_size=page_size)
    cur.execute(f"SELECT COUNT(*) FROM {table_name}")
    db_count = int(cur.fetchone()[0])
    LOGGER.info("Upserted %s: source=%d rows, db_total=%d rows", table_name, len(df), db_count)


def _connect_postgres_with_retry(database_url: str, retries: int = 2) -> psycopg2.extensions.connection:
    """Connect to PostgreSQL via normalized psycopg2 DSN, handling Neon cold starts."""
    # Convert SQLAlchemy dialect prefix back to plain libpq URI for psycopg2.connect
    normalized = normalize_database_url(database_url, require_ssl_remote=True)
    libpq_dsn = normalized.replace("postgresql+psycopg2://", "postgresql://", 1)
    LOGGER.info("Connecting to PostgreSQL: %s", mask_database_url(libpq_dsn))

    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            conn = psycopg2.connect(libpq_dsn, connect_timeout=20)
            conn.autocommit = False
            return conn
        except psycopg2.OperationalError as exc:
            last_err = exc
            if attempt < retries:
                LOGGER.warning("Connection attempt %d failed (Neon cold start?); retrying in 3s...", attempt)
                time.sleep(3)
    assert last_err is not None
    raise last_err


def load_to_postgres(
    tables: dict[str, pd.DataFrame],
    database_url: str,
    schema_path: Path,
    views_path: Path | None = None,
    full_refresh: bool = False,
) -> dict[str, int]:
    """Apply DDL, upsert all tables in FK order, and refresh analytical SQL views."""
    schema_sql = schema_path.read_text(encoding="utf-8")
    load_order: list[tuple[str, str]] = [
        ("dim_date", "date_key"),
        ("dim_supplier", "supplier_id"),
        ("dim_sku", "sku_id"),
        ("dim_customer", "customer_id"),
        ("fact_orders", "order_line_id"),
        ("fact_ad_spend", "spend_id"),
    ]

    conn = _connect_postgres_with_retry(database_url)
    counts: dict[str, int] = {}
    try:
        with conn.cursor() as cur:
            LOGGER.info("Applying schema DDL: %s", schema_path.name)
            cur.execute(schema_sql)

            if full_refresh:
                LOGGER.info("Full refresh enabled: truncating fact tables inside transaction.")
                cur.execute("TRUNCATE TABLE fact_orders, fact_ad_spend;")

            for table_name, pk_col in load_order:
                _upsert_table(cur, table_name, tables[table_name], pk_col)
                cur.execute(f"SELECT COUNT(*) FROM {table_name}")
                counts[table_name] = int(cur.fetchone()[0])

            # Guard against literal PostgreSQL 'NaN' leaking into NUMERIC ratios
            cur.execute(
                "SELECT COUNT(*) FROM fact_orders WHERE contribution_margin_pct = 'NaN'::numeric"
            )
            nan_count = int(cur.fetchone()[0])
            if nan_count > 0:
                raise DataQualityError(f"Detected {nan_count} literal 'NaN' values in fact_orders!")

            if views_path is not None and views_path.exists():
                LOGGER.info("Executing analytical views DDL: %s", views_path.name)
                cur.execute(views_path.read_text(encoding="utf-8"))

        conn.commit()
        LOGGER.info("PostgreSQL transaction committed successfully.")
    except Exception:
        conn.rollback()
        LOGGER.exception("PostgreSQL load failed; transaction rolled back.")
        raise
    finally:
        conn.close()

    return counts


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    """Run the end-to-end ETL pipeline."""
    load_dotenv()
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )

    repo_root = get_repo_root()
    parser = argparse.ArgumentParser(description="Run E-Commerce Unit Economics ETL pipeline.")
    parser.add_argument("--raw-dir", type=Path, default=repo_root / "data" / "raw")
    parser.add_argument("--processed-dir", type=Path, default=repo_root / "data" / "processed")
    parser.add_argument("--schema-path", type=Path, default=repo_root / "sql" / "schema.sql")
    parser.add_argument("--views-path", type=Path, default=repo_root / "sql" / "kpi_views.sql")
    parser.add_argument(
        "--local-only",
        action="store_true",
        help="Validate DQ, transform, and save data/processed/ without connecting to PostgreSQL.",
    )
    parser.add_argument(
        "--full-refresh",
        action="store_true",
        help="Truncate fact_orders and fact_ad_spend inside the load transaction before reloading.",
    )
    args = parser.parse_args()

    raw_tables = extract_raw_data(args.raw_dir)
    run_data_quality_gates(raw_tables)
    transformed = transform_tables(raw_tables)
    save_processed_outputs(transformed, args.processed_dir)

    fo = transformed["fact_orders"]
    null_pct_rows = int(fo["contribution_margin_pct"].isna().sum())
    zero_net_rows = int((fo["net_revenue"] == 0).sum())
    LOGGER.info(
        "Financial summary: orders=%d lines, gross=$%s, net=$%s, cm=$%s, cm_pct_null=%d (zero_net=%d)",
        len(fo),
        f"{fo['gross_revenue'].sum():,.2f}",
        f"{fo['net_revenue'].sum():,.2f}",
        f"{fo['contribution_margin'].sum():,.2f}",
        null_pct_rows,
        zero_net_rows,
    )

    if args.local_only:
        LOGGER.info("Completed in --local-only mode (PostgreSQL load skipped).")
        return

    database_url = os.getenv("DATABASE_URL", "").strip()
    if not database_url:
        raise EnvironmentError(
            "DATABASE_URL is not set. Add it to .env or pass --local-only for offline execution."
        )

    counts = load_to_postgres(
        transformed,
        database_url=database_url,
        schema_path=args.schema_path,
        views_path=args.views_path,
        full_refresh=args.full_refresh,
    )
    LOGGER.info("Live PostgreSQL row counts: %s", counts)


if __name__ == "__main__":
    main()
