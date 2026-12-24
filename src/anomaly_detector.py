"""30-day rolling 2-sigma SKU margin anomaly detector & Slack Block Kit alerter.

Modes:
- Default (live): Queries PostgreSQL via ``DATABASE_URL`` and posts alerts to
  ``SLACK_WEBHOOK_URL`` if any SKU drops below the z-score threshold.
- ``--local``: Reads cleaned offline exports from ``data/processed/``.
- ``--dry-run``: Writes the Slack Block Kit JSON payload to
  ``docs/assets/sample_slack_alert.json`` without sending any HTTP request.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.metrics import (
    ANOMALY_Z_THRESHOLD,
    CRITICAL_Z_THRESHOLD,
    get_repo_root,
    mask_database_url,
    normalize_database_url,
)

LOGGER = logging.getLogger("anomaly_detector")

MAX_SLACK_BLOCKS = 50
MAX_DETAILED_SKUS = 10


# ---------------------------------------------------------------------------
# Data Loading
# ---------------------------------------------------------------------------
def load_daily_sku_margins(
    local: bool = False,
    processed_dir: Path | None = None,
    database_url: str | None = None,
) -> pd.DataFrame:
    """Load daily SKU-grain financial aggregates from local files or PostgreSQL."""
    if local:
        base_dir = processed_dir or (get_repo_root() / "data" / "processed")
        fo_pq = base_dir / "fact_orders.parquet"
        fo_csv = base_dir / "fact_orders.csv"
        sku_pq = base_dir / "dim_sku.parquet"
        sku_csv = base_dir / "dim_sku.csv"

        if fo_pq.exists() and sku_pq.exists():
            orders = pd.read_parquet(fo_pq)
            skus = pd.read_parquet(sku_pq)
        elif fo_csv.exists() and sku_csv.exists():
            orders = pd.read_csv(fo_csv)
            skus = pd.read_csv(sku_csv)
        else:
            raise FileNotFoundError(
                f"Processed data not found in {base_dir}. Run `python src/etl_pipeline.py --local-only` first."
            )

        orders["returned_qty"] = np.where(orders["is_returned"].astype(bool), orders["quantity"], 0)
        daily = (
            orders.groupby(["sku_id", "order_date"], as_index=False)
            .agg(
                orders=("order_id", "nunique"),
                units=("quantity", "sum"),
                returned_units=("returned_qty", "sum"),
                gross_revenue=("gross_revenue", "sum"),
                discount_amount=("discount_amount", "sum"),
                net_revenue=("net_revenue", "sum"),
                total_cogs=("total_cogs", "sum"),
                net_fulfillment_cost=("net_fulfillment_cost", "sum"),
                platform_fee=("platform_fee", "sum"),
                contribution_margin=("contribution_margin", "sum"),
            )
            .merge(skus[["sku_id", "sku_name", "category"]], on="sku_id", how="left")
        )
        return daily

    if not database_url:
        raise EnvironmentError(
            "DATABASE_URL is not set. Add it to .env or pass --local for offline execution."
        )

    sa_url = normalize_database_url(database_url, require_ssl_remote=True)
    LOGGER.info("Loading daily SKU metrics from PostgreSQL: %s", mask_database_url(sa_url))
    engine = create_engine(sa_url, connect_args={"connect_timeout": 20})
    query = text(
        """
        SELECT
            f.sku_id,
            s.sku_name,
            s.category,
            f.order_date::text AS order_date,
            COUNT(DISTINCT f.order_id) AS orders,
            SUM(f.quantity) AS units,
            SUM(CASE WHEN f.is_returned THEN f.quantity ELSE 0 END) AS returned_units,
            SUM(f.gross_revenue)::double precision AS gross_revenue,
            SUM(f.discount_amount)::double precision AS discount_amount,
            SUM(f.net_revenue)::double precision AS net_revenue,
            SUM(f.total_cogs)::double precision AS total_cogs,
            SUM(f.net_fulfillment_cost)::double precision AS net_fulfillment_cost,
            SUM(f.platform_fee)::double precision AS platform_fee,
            SUM(f.contribution_margin)::double precision AS contribution_margin
        FROM fact_orders AS f
        INNER JOIN dim_sku AS s ON f.sku_id = s.sku_id
        GROUP BY f.sku_id, s.sku_name, s.category, f.order_date
        ORDER BY f.sku_id, f.order_date
        """
    )
    with engine.connect() as conn:
        return pd.read_sql(query, conn)


# ---------------------------------------------------------------------------
# Pure Anomaly Detection Logic (Unit-Testable)
# ---------------------------------------------------------------------------
def _infer_likely_driver(row: pd.Series) -> str:
    """Identify the dominant operational driver behind a SKU margin drop."""
    deltas = {
        "Return Rate Spike": max(0.0, float(row["return_rate"]) - float(row["roll_return_rate"])),
        "Shipping Cost Surge": max(
            0.0,
            (float(row["fulfillment_per_unit"]) - float(row["roll_fulfillment_per_unit"]))
            / max(1.0, float(row["gross_rev_per_unit"])),
        ),
        "COGS/Print Spike": max(
            0.0,
            (float(row["cogs_per_unit"]) - float(row["roll_cogs_per_unit"]))
            / max(1.0, float(row["gross_rev_per_unit"])),
        ),
        "Discount Spike": max(0.0, float(row["discount_rate"]) - float(row["roll_discount_rate"])),
    }
    best_driver, best_val = max(deltas.items(), key=lambda kv: kv[1])
    return best_driver if best_val > 0.01 else "Mixed Cost Pressure"


def compute_rolling_anomalies(
    daily_df: pd.DataFrame,
    as_of_date: str | None = None,
    window: int = 30,
    min_periods: int = 14,
    z_threshold: float = ANOMALY_Z_THRESHOLD,
) -> pd.DataFrame:
    """Detect SKUs whose ``as_of_date`` margin % drops below rolling baseline.

    Uses ``shift(1)`` before ``rolling(window)`` so the evaluation day NEVER
    contaminates its own baseline mean or standard deviation. Also captures
    catastrophic 100%-returned loss days (``net_revenue == 0`` and
    ``contribution_margin < 0``) that would otherwise yield ``NaN`` margin %.
    """
    required = {
        "sku_id",
        "order_date",
        "units",
        "returned_units",
        "net_revenue",
        "contribution_margin",
    }
    missing = required - set(daily_df.columns)
    if missing:
        raise ValueError(f"Missing required columns in daily_df: {sorted(missing)}")

    df = daily_df.copy()
    df["order_date"] = pd.to_datetime(df["order_date"]).dt.strftime("%Y-%m-%d")
    if "sku_name" not in df.columns:
        df["sku_name"] = df["sku_id"]
    if "category" not in df.columns:
        df["category"] = "Unknown"
    for col in ("gross_revenue", "discount_amount", "total_cogs", "net_fulfillment_cost"):
        if col not in df.columns:
            df[col] = 0.0

    df = df.sort_values(["sku_id", "order_date"]).reset_index(drop=True)

    # Derived daily ratios with zero-division protection
    units_safe = df["units"].replace(0, np.nan)
    gross_safe = df["gross_revenue"].replace(0, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        df["contribution_margin_pct"] = np.where(
            df["net_revenue"].abs() > 1e-12,
            df["contribution_margin"] / df["net_revenue"],
            np.nan,
        )
    df["return_rate"] = (df["returned_units"] / units_safe).fillna(0.0)
    df["fulfillment_per_unit"] = (df["net_fulfillment_cost"] / units_safe).fillna(0.0)
    df["cogs_per_unit"] = (df["total_cogs"] / units_safe).fillna(0.0)
    df["gross_rev_per_unit"] = (df["gross_revenue"] / units_safe).fillna(0.0)
    df["discount_rate"] = (df["discount_amount"] / gross_safe).fillna(0.0)

    # Prior rolling window (strictly shifted by 1 row to prevent leakage!)
    grouped = df.groupby("sku_id", group_keys=False)
    df["rolling_30d_mean"] = grouped["contribution_margin_pct"].transform(
        lambda s: s.shift(1).rolling(window=window, min_periods=min_periods).mean()
    )
    df["rolling_30d_std"] = grouped["contribution_margin_pct"].transform(
        lambda s: s.shift(1).rolling(window=window, min_periods=min_periods).std(ddof=1)
    )
    df["rolling_days"] = grouped["contribution_margin_pct"].transform(
        lambda s: s.shift(1).rolling(window=window, min_periods=1).count()
    )
    df["roll_return_rate"] = grouped["return_rate"].transform(
        lambda s: s.shift(1).rolling(window=window, min_periods=min_periods).mean()
    ).fillna(0.0)
    df["roll_fulfillment_per_unit"] = grouped["fulfillment_per_unit"].transform(
        lambda s: s.shift(1).rolling(window=window, min_periods=min_periods).mean()
    ).fillna(0.0)
    df["roll_cogs_per_unit"] = grouped["cogs_per_unit"].transform(
        lambda s: s.shift(1).rolling(window=window, min_periods=min_periods).mean()
    ).fillna(0.0)
    df["roll_discount_rate"] = grouped["discount_rate"].transform(
        lambda s: s.shift(1).rolling(window=window, min_periods=min_periods).mean()
    ).fillna(0.0)

    # Guard against zero-variance baselines producing +/-inf z-scores
    df["z_score"] = np.where(
        df["rolling_30d_std"].notna() & (df["rolling_30d_std"] > 1e-9),
        (df["contribution_margin_pct"] - df["rolling_30d_mean"]) / df["rolling_30d_std"],
        np.nan,
    )

    df["is_zero_rev_loss_day"] = (df["net_revenue"].abs() <= 1e-12) & (df["contribution_margin"] < 0)
    df["is_anomaly"] = (
        (df["z_score"].notna() & (df["z_score"] < z_threshold))
        | (df["is_zero_rev_loss_day"] & (df["rolling_days"] >= min_periods))
    )

    target_date = as_of_date or str(df["order_date"].max())
    eval_df = df[df["order_date"] == target_date].copy()
    anomalies = eval_df[eval_df["is_anomaly"]].copy()

    if anomalies.empty:
        return anomalies

    anomalies["severity"] = np.where(
        anomalies["is_zero_rev_loss_day"] | (anomalies["z_score"] < CRITICAL_Z_THRESHOLD),
        "CRITICAL",
        "WARNING",
    )
    anomalies["dollar_impact"] = np.where(
        anomalies["is_zero_rev_loss_day"],
        anomalies["contribution_margin"],
        (anomalies["contribution_margin_pct"] - anomalies["rolling_30d_mean"]) * anomalies["net_revenue"],
    )
    anomalies["likely_driver"] = anomalies.apply(_infer_likely_driver, axis=1)

    # Sort worst z-score first (putting zero-rev loss days at the very top)
    sort_z = anomalies["z_score"].fillna(-999.0)
    anomalies = anomalies.assign(_sort_z=sort_z).sort_values(["_sort_z", "dollar_impact"]).drop(columns=["_sort_z"])
    return anomalies.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Slack Block Kit Formatting & Delivery
# ---------------------------------------------------------------------------
def build_slack_block_kit_payload(
    anomalies_df: pd.DataFrame,
    as_of_date: str,
    z_threshold: float = ANOMALY_Z_THRESHOLD,
) -> dict[str, Any]:
    """Build a valid Slack Block Kit JSON payload (strictly <= 50 blocks)."""
    count = len(anomalies_df)
    if count == 0:
        return {
            "text": f"Margin Monitor ({as_of_date}): No SKU anomalies below {z_threshold:.1f} sigma.",
            "blocks": [
                {
                    "type": "header",
                    "text": {"type": "plain_text", "text": "Daily SKU Margin Monitor — All Clear"},
                },
                {
                    "type": "section",
                    "text": {
                        "type": "mrkdwn",
                        "text": f"No SKUs fell below `{z_threshold:.1f}σ` on *{as_of_date}*.",
                    },
                },
            ],
        }

    critical_count = int((anomalies_df["severity"] == "CRITICAL").sum())
    total_impact = float(anomalies_df["dollar_impact"].sum())
    fmt_usd = lambda v: f"-${abs(v):,.2f}" if v < 0 else f"${v:,.2f}"
    fallback_text = (
        f"Margin Anomaly Alert ({as_of_date}): {count} SKU(s) flagged "
        f"({critical_count} CRITICAL), est. impact {fmt_usd(total_impact)}."
    )

    blocks: list[dict[str, Any]] = [
        {
            "type": "header",
            "text": {
                "type": "plain_text",
                "text": f"POD Margin Anomaly Alert — {as_of_date}",
                "emoji": True,
            },
        },
        {
            "type": "section",
            "fields": [
                {"type": "mrkdwn", "text": f"*Flagged SKUs:*\n{count} ({critical_count} CRITICAL)"},
                {"type": "mrkdwn", "text": f"*Threshold:*\n`z < {z_threshold:.1f}σ` vs. 30d Rolling"},
                {"type": "mrkdwn", "text": f"*Est. Margin Impact:*\n`{fmt_usd(total_impact)}`"},
                {"type": "mrkdwn", "text": f"*Evaluation Date:*\n`{as_of_date}`"},
            ],
        },
        {"type": "divider"},
    ]

    display_df = anomalies_df.head(MAX_DETAILED_SKUS)
    for row in display_df.itertuples(index=False):
        badge = ":red_circle: CRITICAL" if row.severity == "CRITICAL" else ":large_orange_circle: WARNING"
        if row.is_zero_rev_loss_day:
            actual_str = "N/A (100% Returned)"
            z_str = "ZERO_REV_LOSS"
        else:
            actual_str = f"{row.contribution_margin_pct:.1%}"
            z_str = f"{row.z_score:.2f}σ"

        baseline_str = f"{row.rolling_30d_mean:.1%}" if pd.notna(row.rolling_30d_mean) else "N/A"
        blocks.append(
            {
                "type": "section",
                "text": {
                    "type": "mrkdwn",
                    "text": (
                        f"{badge} | *{row.sku_id} — {row.sku_name}* ({row.category})\n"
                        f"• Daily CM%: *{actual_str}* vs. 30d Baseline *{baseline_str}* (`{z_str}`)\n"
                        f"• Daily CM $: `{fmt_usd(row.contribution_margin)}` | Est. Delta vs Baseline: `{fmt_usd(row.dollar_impact)}`\n"
                        f"• Return Rate: `{row.return_rate:.1%}` | Likely Driver: *{row.likely_driver}*"
                    ),
                },
            }
        )

    if count > MAX_DETAILED_SKUS:
        blocks.append(
            {
                "type": "context",
                "elements": [
                    {
                        "type": "mrkdwn",
                        "text": f"_+{count - MAX_DETAILED_SKUS} additional flagged SKU(s) omitted to stay within Slack block limits._",
                    }
                ],
            }
        )

    blocks.append(
        {
            "type": "context",
            "elements": [
                {
                    "type": "mrkdwn",
                    "text": "Automated via *E-Commerce Unit Economics Command Center* | Source: `fact_orders` + `dim_sku`",
                }
            ],
        }
    )

    assert len(blocks) <= MAX_SLACK_BLOCKS, f"Slack Block Kit limit exceeded ({len(blocks)} > 50)."
    return {"text": fallback_text, "blocks": blocks}


def send_slack_alert(payload: dict[str, Any], webhook_url: str, timeout: int = 10) -> None:
    """POST Block Kit JSON payload to a validated HTTPS Slack Incoming Webhook."""
    parsed = urlsplit(webhook_url.strip())
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError("SLACK_WEBHOOK_URL must be a valid https:// URL.")

    resp = requests.post(webhook_url.strip(), json=payload, timeout=timeout)
    if resp.status_code >= 300:
        # Do NOT include webhook_url in error message to prevent secret leakage
        raise RuntimeError(f"Slack webhook request failed with HTTP {resp.status_code}: {resp.text[:200]}")
    LOGGER.info("Slack Block Kit alert delivered successfully (HTTP %d).", resp.status_code)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    """Run rolling margin anomaly detection and emit dry-run JSON or live Slack alert."""
    load_dotenv()
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )

    repo_root = get_repo_root()
    parser = argparse.ArgumentParser(description="Detect >2 sigma daily SKU margin drops.")
    parser.add_argument("--local", action="store_true", help="Read offline files from data/processed/.")
    parser.add_argument("--dry-run", action="store_true", help="Write Slack payload JSON without posting.")
    parser.add_argument("--as-of-date", type=str, default=None, help="Evaluation date (YYYY-MM-DD); defaults to max date.")
    parser.add_argument("--z-threshold", type=float, default=ANOMALY_Z_THRESHOLD, help="Z-score alert threshold.")
    parser.add_argument(
        "--output-json",
        type=Path,
        default=repo_root / "docs" / "assets" / "sample_slack_alert.json",
        help="Destination path for --dry-run JSON payload.",
    )
    args = parser.parse_args()

    daily_df = load_daily_sku_margins(
        local=args.local,
        processed_dir=repo_root / "data" / "processed",
        database_url=os.getenv("DATABASE_URL"),
    )
    eval_date = args.as_of_date or str(pd.to_datetime(daily_df["order_date"]).max().strftime("%Y-%m-%d"))
    anomalies_df = compute_rolling_anomalies(
        daily_df,
        as_of_date=eval_date,
        z_threshold=args.z_threshold,
    )

    LOGGER.info("Evaluated %s: %d SKU anomalies flagged (z < %.1f).", eval_date, len(anomalies_df), args.z_threshold)
    if not anomalies_df.empty:
        cols = ["sku_id", "sku_name", "contribution_margin_pct", "rolling_30d_mean", "z_score", "severity", "likely_driver", "dollar_impact"]
        print("\n=== Flagged Margin Anomalies ===")
        print(anomalies_df[cols].to_string(index=False))

    payload = build_slack_block_kit_payload(anomalies_df, eval_date, z_threshold=args.z_threshold)

    if args.dry_run:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        LOGGER.info("Dry-run Slack Block Kit payload written to %s", args.output_json)
        return

    if anomalies_df.empty:
        LOGGER.info("No anomalies detected; skipping live Slack notification.")
        return

    webhook_url = os.getenv("SLACK_WEBHOOK_URL", "").strip()
    if not webhook_url:
        raise EnvironmentError(
            "SLACK_WEBHOOK_URL is not set. Add it to .env / GitHub Secrets or run with --dry-run."
        )
    send_slack_alert(payload, webhook_url)


if __name__ == "__main__":
    main()
