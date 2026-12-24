"""Focused unit test suite (5 tests) for the E-Commerce Unit Economics pipeline.

All tests run in-memory with zero database or network dependencies.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.ab_pricing_analysis import check_srm
from src.anomaly_detector import compute_rolling_anomalies
from src.etl_pipeline import DataQualityError, run_data_quality_gates
from src.metrics import (
    STATUS_HEALTHY,
    STATUS_LOSS_MAKING,
    STATUS_LOW_MARGIN,
    classify_margin_status,
    compute_order_financials,
)


def _valid_base_tables() -> dict[str, pd.DataFrame]:
    """Minimal valid 5-table fixture passing all ETL data quality gates."""
    suppliers = pd.DataFrame(
        [
            {
                "supplier_id": "SUP-01",
                "supplier_name": "ApexPrint US East",
                "region": "North America",
                "sla_target_days": 3,
                "shipping_surcharge_base": 1.25,
            }
        ]
    )
    skus = pd.DataFrame(
        [
            {
                "sku_id": "SKU-001",
                "sku_name": "Test Hoodie",
                "category": "Hoodies",
                "list_price": 60.0,
                "base_cogs": 15.0,
                "print_cost": 4.0,
                "packaging_cost": 1.5,
                "supplier_id": "SUP-01",
            }
        ]
    )
    customers = pd.DataFrame(
        [
            {
                "customer_id": "CUST-00001",
                "signup_date": "2025-01-01",
                "acquisition_channel": "Organic Social",
                "country": "United States",
            }
        ]
    )
    orders = pd.DataFrame(
        [
            {
                "order_line_id": "OL-000001",
                "order_id": "ORD-000001",
                "order_date": "2025-01-10",
                "customer_id": "CUST-00001",
                "sku_id": "SKU-001",
                "supplier_id": "SUP-01",
                "quantity": 1,
                "discount_amount": 5.0,
                "shipping_charged": 4.95,
                "actual_shipping_cost": 6.50,
                "platform_fee_pct": 0.03,
                "is_returned": False,
                "return_shipping_cost": 0.0,
                "actual_fulfillment_days": 3,
            }
        ]
    )
    ad_spend = pd.DataFrame(
        [
            {
                "spend_id": "SPD-00001",
                "spend_date": "2025-01-10",
                "acquisition_channel": "Organic Social",
                "ad_spend": 50.0,
                "impressions": 5000,
                "clicks": 150,
            }
        ]
    )
    return {
        "dim_supplier": suppliers,
        "dim_sku": skus,
        "dim_customer": customers,
        "fact_orders": orders,
        "fact_ad_spend": ad_spend,
    }


def test_margin_math_with_unrecovered_pod_return_cogs() -> None:
    """Verify exact Section 5 formulas including unrecovered COGS & pre-return fees."""
    df = pd.DataFrame(
        [
            {
                # Normal order: gross=100, disc=10, rev_after_disc=90, net=90
                # cogs=2*(15+4+1)=40, fulfill=(8-5)+0=3, fee=90*0.03=2.70
                # cm = 90 - 40 - 3 - 2.70 = 44.30, cm_pct = 44.30 / 90 = 0.492222
                "quantity": 2,
                "list_price": 50.0,
                "discount_amount": 10.0,
                "base_cogs": 15.0,
                "print_cost": 4.0,
                "packaging_cost": 1.0,
                "shipping_charged": 5.0,
                "actual_shipping_cost": 8.0,
                "platform_fee_pct": 0.03,
                "is_returned": False,
                "return_shipping_cost": 7.0,
            },
            {
                # Returned POD order: gross=50, disc=5, rev_after_disc=45, net=0
                # cogs=1*(15+4+1)=20 (UNRECOVERED!), fulfill=(8-0)+7=15, fee=45*0.03=1.35
                # cm = 0 - 20 - 15 - 1.35 = -36.35, cm_pct = NaN (no ZeroDivisionError/inf!)
                "quantity": 1,
                "list_price": 50.0,
                "discount_amount": 5.0,
                "base_cogs": 15.0,
                "print_cost": 4.0,
                "packaging_cost": 1.0,
                "shipping_charged": 0.0,
                "actual_shipping_cost": 8.0,
                "platform_fee_pct": 0.03,
                "is_returned": True,
                "return_shipping_cost": 7.0,
            },
        ]
    )

    out = compute_order_financials(df)

    # Row 0 (normal)
    assert out.loc[0, "gross_revenue"] == pytest.approx(100.00)
    assert out.loc[0, "order_revenue_after_discount"] == pytest.approx(90.00)
    assert out.loc[0, "net_revenue"] == pytest.approx(90.00)
    assert out.loc[0, "total_cogs"] == pytest.approx(40.00)
    assert out.loc[0, "net_fulfillment_cost"] == pytest.approx(3.00)
    assert out.loc[0, "platform_fee"] == pytest.approx(2.70)
    assert out.loc[0, "contribution_margin"] == pytest.approx(44.30)
    assert out.loc[0, "contribution_margin_pct"] == pytest.approx(44.30 / 90.0, abs=1e-6)
    assert out.loc[0, "margin_status"] == STATUS_HEALTHY

    # Row 1 (returned custom POD garment)
    assert out.loc[1, "net_revenue"] == pytest.approx(0.00)
    assert out.loc[1, "total_cogs"] == pytest.approx(20.00)
    assert out.loc[1, "net_fulfillment_cost"] == pytest.approx(15.00)
    assert out.loc[1, "platform_fee"] == pytest.approx(1.35)
    assert out.loc[1, "contribution_margin"] == pytest.approx(-36.35)
    assert pd.isna(out.loc[1, "contribution_margin_pct"])
    assert not np.isinf(out.loc[1, "contribution_margin_pct"])
    assert out.loc[1, "margin_status"] == STATUS_LOSS_MAKING


def test_margin_status_classification() -> None:
    """Verify exact tier boundaries and NaN-with-negative-margin classification."""
    assert classify_margin_status(-0.0001, -0.01) == STATUS_LOSS_MAKING
    assert classify_margin_status(-0.25, -10.0) == STATUS_LOSS_MAKING
    assert classify_margin_status(0.0, 0.0) == STATUS_LOW_MARGIN
    assert classify_margin_status(0.1499, 14.99) == STATUS_LOW_MARGIN
    assert classify_margin_status(0.15, 15.0) == STATUS_HEALTHY
    assert classify_margin_status(0.42, 42.0) == STATUS_HEALTHY
    # 100%-returned day: NULL margin_pct with negative CM MUST map to Loss-Making
    assert classify_margin_status(None, -25.0) == STATUS_LOSS_MAKING
    assert classify_margin_status(float("nan"), -25.0) == STATUS_LOSS_MAKING


def test_anomaly_zscore_detection_and_no_leakage() -> None:
    """Verify >2.5 sigma detection, shift(1) no-leakage, zero-std guard, and 100% return alert."""
    dates = pd.date_range("2025-11-27", periods=35, freq="D").strftime("%Y-%m-%d")
    rng = np.random.default_rng(42)

    rows = []
    # SKU-A: 34 normal days (~40% +/- 3%) + sharp crash on final day (-30%)
    for i, dt in enumerate(dates):
        is_last = i == 34
        net_rev = 100.0
        cm = -30.0 if is_last else float(40.0 + rng.normal(0.0, 3.0))
        rows.append(
            {
                "sku_id": "SKU-A",
                "sku_name": "Alpha Hoodie",
                "category": "Hoodies",
                "order_date": dt,
                "units": 4,
                "returned_units": 2 if is_last else 0,
                "gross_revenue": 120.0,
                "discount_amount": 0.0,
                "net_revenue": net_rev,
                "total_cogs": 40.0,
                "net_fulfillment_cost": 10.0,
                "contribution_margin": cm,
            }
        )
    # SKU-FLAT: zero-variance baseline (std == 0) must NOT crash or produce +/-inf
    for dt in dates:
        rows.append(
            {
                "sku_id": "SKU-FLAT",
                "sku_name": "Flat Tote",
                "category": "Tote Bags",
                "order_date": dt,
                "units": 2,
                "returned_units": 0,
                "gross_revenue": 50.0,
                "discount_amount": 0.0,
                "net_revenue": 50.0,
                "total_cogs": 20.0,
                "net_fulfillment_cost": 5.0,
                "contribution_margin": 25.0,
            }
        )
    # SKU-RET: 100%-returned loss on final day (net_revenue == 0, cm < 0)
    for i, dt in enumerate(dates):
        is_last = i == 34
        rows.append(
            {
                "sku_id": "SKU-RET",
                "sku_name": "Return Tee",
                "category": "Graphic Tees",
                "order_date": dt,
                "units": 2,
                "returned_units": 2 if is_last else 0,
                "gross_revenue": 60.0,
                "discount_amount": 0.0,
                "net_revenue": 0.0 if is_last else 60.0,
                "total_cogs": 20.0,
                "net_fulfillment_cost": 15.0 if is_last else 5.0,
                "contribution_margin": -35.0 if is_last else 30.0,
            }
        )

    daily_df = pd.DataFrame(rows)
    anomalies = compute_rolling_anomalies(daily_df, as_of_date=dates[-1])

    flagged_ids = set(anomalies["sku_id"])
    assert "SKU-A" in flagged_ids
    assert "SKU-RET" in flagged_ids
    assert "SKU-FLAT" not in flagged_ids

    sku_a = anomalies[anomalies["sku_id"] == "SKU-A"].iloc[0]
    assert sku_a["z_score"] < -2.5
    assert sku_a["severity"] == "CRITICAL"
    # Baseline mean must exclude final day's -0.30 crash (proves shift(1) worked)
    assert sku_a["rolling_30d_mean"] > 0.35

    sku_ret = anomalies[anomalies["sku_id"] == "SKU-RET"].iloc[0]
    assert bool(sku_ret["is_zero_rev_loss_day"]) is True
    assert sku_ret["severity"] == "CRITICAL"


def test_dq_gates_reject_duplicates_and_nulls() -> None:
    """Verify automated DQ gates raise DataQualityError on duplicates, nulls, and bad FKs."""
    # Baseline valid fixture must pass
    run_data_quality_gates(_valid_base_tables())

    # 1. Duplicate primary key
    dup_tables = _valid_base_tables()
    dup_tables["fact_orders"] = pd.concat(
        [dup_tables["fact_orders"], dup_tables["fact_orders"]], ignore_index=True
    )
    with pytest.raises(DataQualityError, match="duplicate"):
        run_data_quality_gates(dup_tables)

    # 2. NULL critical column
    null_tables = _valid_base_tables()
    null_tables["fact_orders"].loc[0, "sku_id"] = None
    with pytest.raises(DataQualityError, match="NULL"):
        run_data_quality_gates(null_tables)

    # 3. Negative / zero quantity
    bad_qty_tables = _valid_base_tables()
    bad_qty_tables["fact_orders"].loc[0, "quantity"] = 0
    with pytest.raises(DataQualityError, match="quantity"):
        run_data_quality_gates(bad_qty_tables)

    # 4. Orphan foreign key
    orphan_tables = _valid_base_tables()
    orphan_tables["fact_orders"].loc[0, "sku_id"] = "SKU-999"
    with pytest.raises(DataQualityError, match="orphan FK"):
        run_data_quality_gates(orphan_tables)

    # 5. Order placed before customer signup_date
    date_tables = _valid_base_tables()
    date_tables["fact_orders"].loc[0, "order_date"] = "2024-12-20"
    with pytest.raises(DataQualityError, match="signup_date"):
        run_data_quality_gates(date_tables)


def test_srm_imbalance_flag() -> None:
    """Verify Chi-Square SRM test passes balanced splits and flags biased splits."""
    balanced = check_srm(n_control=20020, n_variant=19980)
    assert balanced["srm_detected"] is False
    assert balanced["p_value"] >= 0.01

    imbalanced = check_srm(n_control=20600, n_variant=19400)
    assert imbalanced["srm_detected"] is True
    assert imbalanced["p_value"] < 0.01
