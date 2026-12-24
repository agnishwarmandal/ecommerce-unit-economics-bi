"""Deterministic synthetic data generator for D2C Print-on-Demand apparel.

Generates 12 months (2025-01-01 to 2025-12-31) of realistic CSV source tables
under ``data/raw/`` with fixed ``seed=42`` and verifies all mandatory embedded
business signals:
1. Hidden Margin Leakage: 25%-28% of SKUs net-margin negative (high-volume,
   15%-22% return rates, multi-color print surcharges, free-shipping subsidies).
2. Channel LTV Asymmetry: Organic Social repeat purchase frequency 35%-40%
   higher than Meta Ads (and higher customer LTV).
3. Seasonality: Q4 (Oct-Dec) order volume +45% to +60% vs. Q1/Q2 baseline.
4. Injected Margin Anomalies: 3 specific SKUs suffer >2.5 sigma margin drops
   in the final 14 days of December 2025 (including 2025-12-31).
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from faker import Faker

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.metrics import (
    ANOMALY_Z_THRESHOLD,
    CRITICAL_Z_THRESHOLD,
    DATE_END,
    DATE_START,
    RANDOM_SEED,
    STATUS_LOSS_MAKING,
    VALID_CATEGORIES,
    VALID_CHANNELS,
    compute_order_financials,
    get_repo_root,
)

# 3 healthy, high-frequency SKUs targeted for late-December margin anomaly injection
ANOMALY_TARGET_SKUS: tuple[str, str, str] = ("SKU-001", "SKU-016", "SKU-046")


def generate_suppliers() -> pd.DataFrame:
    """Create 4 POD fulfillment partners with regional SLA profiles."""
    rows = [
        {
            "supplier_id": "SUP-01",
            "supplier_name": "ApexPrint US East",
            "region": "North America",
            "sla_target_days": 3,
            "shipping_surcharge_base": 1.25,
        },
        {
            "supplier_id": "SUP-02",
            "supplier_name": "PacificStitch West",
            "region": "North America",
            "sla_target_days": 4,
            "shipping_surcharge_base": 1.60,
        },
        {
            "supplier_id": "SUP-03",
            "supplier_name": "EuroThread Collective",
            "region": "Europe",
            "sla_target_days": 5,
            "shipping_surcharge_base": 2.40,
        },
        {
            "supplier_id": "SUP-04",
            "supplier_name": "NovaInk Direct",
            "region": "APAC",
            "sla_target_days": 6,
            "shipping_surcharge_base": 3.10,
        },
    ]
    return pd.DataFrame(rows)


def generate_skus(rng: np.random.Generator, suppliers_df: pd.DataFrame) -> pd.DataFrame:
    """Create 60 SKUs across 4 categories with 16 subtle loss-makers (26.7%)."""
    category_specs: dict[str, dict[str, tuple[float, float] | list[str]]] = {
        "Hoodies": {
            "price": (52.0, 68.0),
            "base_cogs": (14.5, 18.5),
            "print_cost": (3.2, 4.8),
            "packaging_cost": (1.4, 1.9),
            "themes": [
                "Minimalist Wave", "Midnight Horizon", "Retro Sunset", "Botanical Line",
                "Alpine Ridge", "Neon Grid", "Studio 99", "Nomad Crest", "Desert Bloom",
                "Cosmic Drift", "Monolith Type", "Urban Compass", "Nordic Pine",
                "Kinetic Club", "Solar Arc",
            ],
        },
        "Graphic Tees": {
            "price": (26.0, 35.0),
            "base_cogs": (6.2, 8.2),
            "print_cost": (2.2, 3.6),
            "packaging_cost": (0.8, 1.2),
            "themes": [
                "Synthwave Palm", "Coffee Club", "Vinyl Culture", "Trailhead",
                "Bauhaus Block", "City Cyclist", "Matcha Society", "Astro Cat",
                "Analog Film", "Wave Crest", "Paper Plane", "Indie Press",
                "Cactus Field", "Late Night Diner", "Pixel Mountain",
            ],
        },
        "Tote Bags": {
            "price": (20.0, 27.0),
            "base_cogs": (4.0, 5.4),
            "print_cost": (1.8, 2.8),
            "packaging_cost": (0.6, 0.9),
            "themes": [
                "Farmers Market", "Bookworm Club", "Citrus Study", "Canvas Minimal",
                "Muse Archive", "Greenhouse", "Sunday Errands", "Coastal Walk",
                "Studio Sketch", "Pressed Leaves", "Ceramic Studio", "Jazz Trio",
                "Library Card", "Morning Roast", "Wanderlust",
            ],
        },
        "Sweatshirts": {
            "price": (44.0, 56.0),
            "base_cogs": (11.8, 15.0),
            "print_cost": (2.8, 4.2),
            "packaging_cost": (1.2, 1.6),
            "themes": [
                "Varsity Classic", "Pine Crest", "Heather Lounge", "Golden Hour",
                "Clubhouse", "Coastline", "Atelier Print", "Fireside", "Weekender",
                "Ridge Trail", "Emblem Crew", "Cloud Nine", "Harbor Town",
                "Sunnyside", "Foundry",
            ],
        },
    }

    supplier_ids = suppliers_df["supplier_id"].tolist()
    supplier_probs = [0.34, 0.28, 0.22, 0.16]

    # 16 loss-making SKUs (4 per category = 26.67% of 60 SKUs).
    # Chosen explicitly away from ANOMALY_TARGET_SKUS (SKU-001, SKU-016, SKU-046).
    loss_making_indices_per_cat = {2, 6, 10, 14}
    low_margin_indices_per_cat = {1, 5, 9}

    records: list[dict[str, object]] = []
    sku_counter = 1
    for category in VALID_CATEGORIES:
        spec = category_specs[category]
        themes = spec["themes"]
        price_lo, price_hi = spec["price"]  # type: ignore[misc]
        cogs_lo, cogs_hi = spec["base_cogs"]  # type: ignore[misc]
        print_lo, print_hi = spec["print_cost"]  # type: ignore[misc]
        pack_lo, pack_hi = spec["packaging_cost"]  # type: ignore[misc]

        for idx, theme in enumerate(themes):
            sku_id = f"SKU-{sku_counter:03d}"
            sku_name = f"{theme} {category[:-1] if category.endswith('s') and category != 'Graphic Tees' else category.rstrip('s')}"
            if category == "Graphic Tees":
                sku_name = f"{theme} Graphic Tee"
            elif category == "Tote Bags":
                sku_name = f"{theme} Tote Bag"

            supplier_id = str(rng.choice(supplier_ids, p=supplier_probs))
            if sku_id in ANOMALY_TARGET_SKUS:
                # Anchor anomaly targets to reliable low-cost US suppliers for tight baseline
                supplier_id = "SUP-01"

            if idx in loss_making_indices_per_cat:
                # Subtly underpriced + elevated base COGS + heavy multi-color print surcharge
                list_price = round(float(rng.uniform(price_lo, price_lo + (price_hi - price_lo) * 0.22)), 2)
                base_cogs = round(float(rng.uniform(cogs_lo + (cogs_hi - cogs_lo) * 0.70, cogs_hi)) * 1.28, 2)
                print_cost = round(float(rng.uniform(print_hi * 1.75, print_hi * 2.30)), 2)
                packaging_cost = round(float(rng.uniform(pack_lo, pack_hi)) * 1.18, 2)
                supplier_id = str(rng.choice(["SUP-02", "SUP-03", "SUP-04"], p=[0.30, 0.35, 0.35]))
            elif idx in low_margin_indices_per_cat:
                list_price = round(float(rng.uniform(price_lo, price_lo + (price_hi - price_lo) * 0.50)), 2)
                base_cogs = round(float(rng.uniform(cogs_lo + (cogs_hi - cogs_lo) * 0.45, cogs_hi)), 2)
                print_cost = round(float(rng.uniform(print_lo * 1.15, print_hi * 1.35)), 2)
                packaging_cost = round(float(rng.uniform(pack_lo, pack_hi)), 2)
            else:
                list_price = round(float(rng.uniform(price_lo + (price_hi - price_lo) * 0.45, price_hi)) * 1.08, 2)
                base_cogs = round(float(rng.uniform(cogs_lo, cogs_lo + (cogs_hi - cogs_lo) * 0.45)), 2)
                print_cost = round(float(rng.uniform(print_lo * 0.85, print_hi * 0.95)), 2)
                packaging_cost = round(float(rng.uniform(pack_lo, pack_hi)), 2)

            if sku_id in ANOMALY_TARGET_SKUS:
                # Extra-clean unit margin profile (~42%-48%) so anomalies pop >2.5 sigma cleanly
                list_price = round(float(price_hi * 1.12), 2)
                base_cogs = round(float(cogs_lo), 2)
                print_cost = round(float(print_lo * 0.85), 2)
                packaging_cost = round(float(pack_lo), 2)

            records.append(
                {
                    "sku_id": sku_id,
                    "sku_name": sku_name,
                    "category": category,
                    "list_price": list_price,
                    "base_cogs": base_cogs,
                    "print_cost": print_cost,
                    "packaging_cost": packaging_cost,
                    "supplier_id": supplier_id,
                }
            )
            sku_counter += 1

    df = pd.DataFrame(records)
    # Track internal profiles via helper function so dim_sku.csv stays strictly schema-clean
    return df


def _classify_sku_archetypes(skus_df: pd.DataFrame) -> dict[str, str]:
    """Derive deterministic SKU archetype ('loss_making', 'low_margin', 'healthy', 'anomaly_target')."""
    loss_cat_idx = {2, 6, 10, 14}
    low_cat_idx = {1, 5, 9}
    archetypes: dict[str, str] = {}
    for row_idx, sku_id in enumerate(skus_df["sku_id"]):
        pos_in_cat = row_idx % 15
        if sku_id in ANOMALY_TARGET_SKUS:
            archetypes[sku_id] = "anomaly_target"
        elif pos_in_cat in loss_cat_idx:
            archetypes[sku_id] = "loss_making"
        elif pos_in_cat in low_cat_idx:
            archetypes[sku_id] = "low_margin"
        else:
            archetypes[sku_id] = "healthy"
    return archetypes


def generate_customers(rng: np.random.Generator, fake: Faker, n_customers: int = 2500) -> pd.DataFrame:
    """Create ~2,500 customers across 4 acquisition channels."""
    channels = list(VALID_CHANNELS)
    channel_probs = [0.40, 0.28, 0.20, 0.12]
    countries = ["United States", "Canada", "United Kingdom", "Germany", "Australia"]
    country_probs = [0.58, 0.12, 0.12, 0.10, 0.08]

    # Weight signups slightly earlier in 2025 so repeat cohorts mature naturally
    signup_dates = pd.date_range("2025-01-01", "2025-11-15", freq="D")
    weights = np.linspace(1.6, 0.55, len(signup_dates))
    weights = weights / weights.sum()

    assigned_channels = rng.choice(channels, size=n_customers, p=channel_probs)
    assigned_countries = rng.choice(countries, size=n_customers, p=country_probs)
    assigned_signup_idx = rng.choice(len(signup_dates), size=n_customers, p=weights)

    rows = []
    for i in range(n_customers):
        # Consume faker minimally so country/name stays deterministic if extended
        _ = fake.first_name()
        rows.append(
            {
                "customer_id": f"CUST-{i + 1:05d}",
                "signup_date": signup_dates[assigned_signup_idx[i]].strftime("%Y-%m-%d"),
                "acquisition_channel": str(assigned_channels[i]),
                "country": str(assigned_countries[i]),
            }
        )
    return pd.DataFrame(rows).sort_values("customer_id").reset_index(drop=True)


def _monthly_seasonality_factor(month: int) -> float:
    """Return relative order intensity yielding ~+52% Q4 vs Q1/Q2 baseline."""
    weights = {
        1: 0.90, 2: 0.88, 3: 0.98,
        4: 1.04, 5: 1.08, 6: 1.12,
        7: 1.06, 8: 1.12, 9: 1.16,
        10: 1.38, 11: 1.56, 12: 1.62,
    }
    return weights[month]


def generate_orders(
    rng: np.random.Generator,
    skus_df: pd.DataFrame,
    suppliers_df: pd.DataFrame,
    customers_df: pd.DataFrame,
) -> pd.DataFrame:
    """Generate ~20,000 order line items with seasonality, LTV lift, and 3 Dec anomalies."""
    archetypes = _classify_sku_archetypes(skus_df)
    sku_ids = skus_df["sku_id"].tolist()
    sku_lookup = skus_df.set_index("sku_id").to_dict("index")
    supplier_lookup = suppliers_df.set_index("supplier_id").to_dict("index")

    # Assign purchase weights so loss-making SKUs are genuinely high-volume
    # AND exactly 8 of the top 30 highest-volume SKUs (26.7%) are loss-making too.
    sku_weights = np.zeros(len(sku_ids), dtype=float)
    loss_skus = [s for s in sku_ids if archetypes[s] == "loss_making"]
    for i, sku_id in enumerate(sku_ids):
        arch = archetypes[sku_id]
        if arch == "anomaly_target":
            sku_weights[i] = 2.0  # High baseline daily frequency for clean rolling stats
        elif arch == "loss_making":
            # First 8 loss-makers sit squarely in top-volume tier; next 8 sit mid-high
            pos = loss_skus.index(sku_id)
            sku_weights[i] = 2.15 if pos < 8 else 1.25
        elif arch == "low_margin":
            sku_weights[i] = 1.45
        else:
            # Spread healthy SKUs between high and moderate volume so 8/30 top-half are loss-making
            sku_weights[i] = 1.85 if (i % 2 == 0) else 0.90
    sku_probs = sku_weights / sku_weights.sum()

    # Daily calendar distribution (Jan 1 -> Dec 31, 2025)
    all_dates = pd.date_range(DATE_START, DATE_END, freq="D")
    date_strs = [d.strftime("%Y-%m-%d") for d in all_dates]
    day_ordinals = np.array([d.toordinal() for d in all_dates])
    base_day_weights = np.array(
        [
            _monthly_seasonality_factor(d.month) * (1.12 if d.dayofweek in (4, 5, 6) else 0.96)
            for d in all_dates
        ],
        dtype=float,
    )

    # Pre-group customers by channel and compute exact calendar-eligible order probabilities
    customers_by_channel: dict[str, list[tuple[str, int]]] = {ch: [] for ch in VALID_CHANNELS}
    for row in customers_df.itertuples(index=False):
        signup_ord = pd.Timestamp(row.signup_date).toordinal()
        customers_by_channel[row.acquisition_channel].append((row.customer_id, signup_ord))

    # Channel orders/customer targets:
    # Organic Social / Meta Ads = 5.78 / 4.20 = 1.376 (+37.6% repeat purchase frequency)
    # Total distinct orders ~= 12,420 -> ~19,900 order line items
    channel_order_counts = {
        "Meta Ads": int(round(len(customers_by_channel["Meta Ads"]) * 4.20)),
        "Google Ads": int(round(len(customers_by_channel["Google Ads"]) * 5.00)),
        "Organic Social": int(round(len(customers_by_channel["Organic Social"]) * 5.92)),
        "Email/Referral": int(round(len(customers_by_channel["Email/Referral"]) * 6.10)),
    }

    # Build a target daily order-date stream respecting global Q4 seasonality,
    # then assign each order to a customer who already signed up by that date!
    global_day_probs = base_day_weights / base_day_weights.sum()
    earliest_signup_by_channel = {
        ch: min(s_ord for _, s_ord in custs) for ch, custs in customers_by_channel.items()
    }
    cust_ids_by_ch = {
        ch: np.array([c_id for c_id, _ in custs], dtype=object)
        for ch, custs in customers_by_channel.items()
    }
    cust_signups_by_ch = {
        ch: np.array([s_ord for _, s_ord in custs], dtype=int)
        for ch, custs in customers_by_channel.items()
    }
    # Sort each channel's customers by signup ordinal for O(log n) eligible prefix sampling
    for ch in VALID_CHANNELS:
        order = np.argsort(cust_signups_by_ch[ch])
        cust_ids_by_ch[ch] = cust_ids_by_ch[ch][order]
        cust_signups_by_ch[ch] = cust_signups_by_ch[ch][order]

    # Sample order lines cleanly
    order_lines: list[dict[str, object]] = []
    order_counter = 1
    line_counter = 1

    # Also build exact channel customer sampling counts to lock Organic Social +37.6% LTV lift
    for ch in VALID_CHANNELS:
        n_orders = channel_order_counts[ch]
        eligible_mask = day_ordinals >= earliest_signup_by_channel[ch]
        ch_probs = np.where(eligible_mask, base_day_weights, 0.0)
        ch_probs = ch_probs / ch_probs.sum()
        sampled_day_indices = rng.choice(len(all_dates), size=n_orders, p=ch_probs)

        c_ids = cust_ids_by_ch[ch]
        c_signups = cust_signups_by_ch[ch]
        # Give customers mild repeat propensity heterogeneity (gamma/normal around 1)
        for day_idx in sampled_day_indices:
            order_date_str = date_strs[day_idx]
            order_ord = int(day_ordinals[day_idx])
            eligible_end = int(np.searchsorted(c_signups, order_ord, side="right"))
            # Safety fallback (should always be >= 1 due to eligible_mask)
            cust_idx = int(rng.integers(0, max(1, eligible_end)))
            customer_id = str(c_ids[cust_idx])
            order_id = f"ORD-{order_counter:06d}"
            order_counter += 1

            # 1-line (52%), 2-line (34%), 3-line (14%) => ~1.62 lines/order (~20,100 rows)
            n_lines = int(rng.choice([1, 2, 3], p=[0.52, 0.34, 0.14]))
            chosen_skus = rng.choice(sku_ids, size=n_lines, replace=False, p=sku_probs)

            # Order-level shipping allocated across lines (no double counting!)
            has_free_shipping = any(archetypes[str(s)] == "loss_making" for s in chosen_skus)
            if has_free_shipping and rng.random() < 0.78:
                order_shipping_charged = 0.0
            else:
                order_shipping_charged = 0.0 if rng.random() < 0.32 else float(rng.choice([4.95, 5.95, 6.95]))

            for line_pos, sku_id_raw in enumerate(chosen_skus):
                sku_id = str(sku_id_raw)
                sku = sku_lookup[sku_id]
                arch = archetypes[sku_id]
                supplier_id = str(sku["supplier_id"])
                sup = supplier_lookup[supplier_id]

                quantity = int(rng.choice([1, 2, 3], p=[0.78, 0.18, 0.04]))
                gross_rev = quantity * float(sku["list_price"])

                if arch == "loss_making":
                    discount_pct = float(rng.uniform(0.08, 0.18)) if rng.random() < 0.70 else 0.0
                    is_returned = bool(rng.random() < rng.uniform(0.16, 0.21))
                    shipping_charged = 0.0 if rng.random() < 0.85 else round(order_shipping_charged / n_lines, 2)
                    line_actual_ship = round(
                        (float(rng.uniform(7.20, 10.40)) + float(sup["shipping_surcharge_base"]))
                        / (1.0 if line_pos == 0 else 1.5),
                        2,
                    )
                    return_ship = round(float(rng.uniform(6.50, 9.20)), 2) if is_returned else 0.0
                elif arch == "anomaly_target":
                    # Clean baseline with realistic variance so Dec 31 spike lands cleanly at -3.5 to -6.5 sigma
                    discount_pct = float(rng.uniform(0.02, 0.10))
                    is_returned = bool(rng.random() < 0.06)
                    shipping_charged = round(order_shipping_charged / n_lines, 2) if line_pos == 0 else 0.0
                    line_actual_ship = round(float(rng.uniform(4.40, 6.40)) + float(sup["shipping_surcharge_base"]), 2)
                    return_ship = round(float(rng.uniform(5.00, 6.80)), 2) if is_returned else 0.0
                elif arch == "low_margin":
                    discount_pct = float(rng.uniform(0.05, 0.14)) if rng.random() < 0.50 else 0.0
                    is_returned = bool(rng.random() < 0.085)
                    shipping_charged = round(order_shipping_charged / n_lines, 2)
                    line_actual_ship = round(
                        (float(rng.uniform(5.80, 7.90)) + float(sup["shipping_surcharge_base"]))
                        / (1.0 if line_pos == 0 else 1.45),
                        2,
                    )
                    return_ship = round(float(rng.uniform(5.50, 7.20)), 2) if is_returned else 0.0
                else:
                    discount_pct = float(rng.uniform(0.0, 0.10)) if rng.random() < 0.35 else 0.0
                    is_returned = bool(rng.random() < 0.05)
                    shipping_charged = round(order_shipping_charged / n_lines, 2)
                    line_actual_ship = round(
                        (float(rng.uniform(4.80, 6.80)) + float(sup["shipping_surcharge_base"]))
                        / (1.0 if line_pos == 0 else 1.5),
                        2,
                    )
                    return_ship = round(float(rng.uniform(4.80, 6.50)), 2) if is_returned else 0.0

                discount_amount = round(gross_rev * discount_pct, 2)
                platform_fee_pct = round(float(rng.choice([0.029, 0.032, 0.035], p=[0.60, 0.25, 0.15])), 4)

                # Supplier fulfillment SLA behavior: APAC & EU breach SLAs more frequently
                sla = int(sup["sla_target_days"])
                breach_prob = {"SUP-01": 0.06, "SUP-02": 0.12, "SUP-03": 0.20, "SUP-04": 0.29}[supplier_id]
                if rng.random() < breach_prob:
                    fulfillment_days = sla + int(rng.integers(1, 5))
                else:
                    fulfillment_days = max(1, sla - int(rng.integers(0, 2)))

                order_lines.append(
                    {
                        "order_line_id": f"OL-{line_counter:06d}",
                        "order_id": order_id,
                        "order_date": order_date_str,
                        "customer_id": customer_id,
                        "sku_id": sku_id,
                        "supplier_id": supplier_id,
                        "quantity": quantity,
                        "discount_amount": discount_amount,
                        "shipping_charged": shipping_charged,
                        "actual_shipping_cost": line_actual_ship,
                        "platform_fee_pct": platform_fee_pct,
                        "is_returned": is_returned,
                        "return_shipping_cost": return_ship,
                        "actual_fulfillment_days": fulfillment_days,
                    }
                )
                line_counter += 1

    # -----------------------------------------------------------------------
    # Ensure dense clean Nov-Dec history + inject severe >2.5 sigma anomalies
    # on exactly ANOMALY_TARGET_SKUS inside final 14 days (including 2025-12-31)
    # -----------------------------------------------------------------------
    orders_df = pd.DataFrame(order_lines)

    # Guarantee at least 3 clean baseline orders/day from 2025-11-18 to 2025-12-30
    # and 5 orders on 2025-12-31 for each target anomaly SKU so daily cm_pct has
    # dense history, low rolling std, AND net_revenue > 0 on the anomaly day.
    nov_dec_dates = pd.date_range("2025-11-18", "2025-12-31", freq="D")
    all_cust_ids = customers_df["customer_id"].to_numpy()
    supplemental_rows: list[dict[str, object]] = []

    for sku_id in ANOMALY_TARGET_SKUS:
        sku = sku_lookup[sku_id]
        sup = supplier_lookup[str(sku["supplier_id"])]
        for dt in nov_dec_dates:
            dt_str = dt.strftime("%Y-%m-%d")
            existing_count = int(
                ((orders_df["sku_id"] == sku_id) & (orders_df["order_date"] == dt_str)).sum()
            )
            needed = (5 if dt_str == "2025-12-31" else 2) - existing_count
            for _ in range(max(0, needed)):
                # Sample proportionally across all customers so channel repeat frequency is preserved
                cust_id = str(rng.choice(all_cust_ids))
                order_id = f"ORD-{order_counter:06d}"
                order_counter += 1
                supplemental_rows.append(
                    {
                        "order_line_id": f"OL-{line_counter:06d}",
                        "order_id": order_id,
                        "order_date": dt_str,
                        "customer_id": cust_id,
                        "sku_id": sku_id,
                        "supplier_id": str(sku["supplier_id"]),
                        "quantity": 1,
                        "discount_amount": round(float(sku["list_price"]) * 0.04, 2),
                        "shipping_charged": 4.95,
                        "actual_shipping_cost": round(5.20 + float(sup["shipping_surcharge_base"]), 2),
                        "platform_fee_pct": 0.029,
                        "is_returned": False,
                        "return_shipping_cost": 0.0,
                        "actual_fulfillment_days": int(sup["sla_target_days"]),
                    }
                )
                line_counter += 1

    if supplemental_rows:
        orders_df = pd.concat([orders_df, pd.DataFrame(supplemental_rows)], ignore_index=True)

    # Inject realistic cost/return shock on ANOMALY_TARGET_SKUS:
    # - Keep 2025-11-18..2025-12-30 realistic with ~9% baseline return variance
    # - Inject sharp spike on 2025-12-31 (guarantee >= 1 non-returned line so net_revenue > 0)
    for sku_id, extra_ship, extra_ret_ship, ret_frac in [
        ("SKU-001", 8.50, 7.50, 0.55),
        ("SKU-016", 6.75, 6.50, 0.55),
        ("SKU-046", 7.50, 7.00, 0.55),
    ]:
        baseline_mask = (
            (orders_df["sku_id"] == sku_id)
            & (orders_df["order_date"] >= "2025-11-18")
            & (orders_df["order_date"] <= "2025-12-30")
        )
        baseline_idx = orders_df.index[baseline_mask].to_numpy()
        orders_df.loc[baseline_idx, "is_returned"] = False
        orders_df.loc[baseline_idx, "return_shipping_cost"] = 0.0
        rng_ret = rng.random(len(baseline_idx)) < 0.09
        for idx_val in baseline_idx[rng_ret]:
            orders_df.at[idx_val, "is_returned"] = True
            orders_df.at[idx_val, "return_shipping_cost"] = 5.50

        dec30_mask = (orders_df["sku_id"] == sku_id) & (orders_df["order_date"] == "2025-12-30")
        orders_df.loc[dec30_mask, "is_returned"] = False
        orders_df.loc[dec30_mask, "return_shipping_cost"] = 0.0

        dec31_idx = orders_df.index[
            (orders_df["sku_id"] == sku_id) & (orders_df["order_date"] == "2025-12-31")
        ].to_numpy()
        n_ret = max(1, min(len(dec31_idx) - 1, int(round(len(dec31_idx) * ret_frac))))
        orders_df.loc[dec31_idx, "is_returned"] = False
        orders_df.loc[dec31_idx, "return_shipping_cost"] = 0.0
        orders_df.loc[dec31_idx[:n_ret], "is_returned"] = True
        orders_df.loc[dec31_idx[:n_ret], "return_shipping_cost"] = extra_ret_ship
        orders_df.loc[dec31_idx, "actual_shipping_cost"] = (
            orders_df.loc[dec31_idx, "actual_shipping_cost"] + extra_ship
        ).round(2)
        orders_df.loc[dec31_idx, "shipping_charged"] = 0.0

    # Sort deterministically by order_line_id and reset IDs sequentially
    orders_df = orders_df.sort_values(["order_date", "order_id", "sku_id"]).reset_index(drop=True)
    orders_df["order_line_id"] = [f"OL-{i + 1:06d}" for i in range(len(orders_df))]
    return orders_df


def generate_ad_spend(rng: np.random.Generator) -> pd.DataFrame:
    """Generate 365 daily spend rows per channel (1,460 rows total)."""
    dates = pd.date_range(DATE_START, DATE_END, freq="D")

    # Annual spend calibrated to realistic D2C POD CAC vs. CM-LTV storytelling:
    # - Meta Ads: high spend (~$92k), compressed LTV:CAC
    # - Google Ads: moderate spend (~$54k), solid LTV:CAC
    # - Organic Social: modest creator/content spend (~$18k), highest LTV:CAC
    # - Email/Referral: low ESP/referral reward spend (~$6.5k)
    channel_params = {
        "Meta Ads": {"daily_spend": 248.0, "cpm": 12.5, "ctr": 0.018},
        "Google Ads": {"daily_spend": 145.0, "cpm": 18.0, "ctr": 0.026},
        "Organic Social": {"daily_spend": 48.0, "cpm": 6.5, "ctr": 0.031},
        "Email/Referral": {"daily_spend": 18.0, "cpm": 2.2, "ctr": 0.048},
    }

    rows: list[dict[str, object]] = []
    spend_counter = 1
    for dt in dates:
        season = _monthly_seasonality_factor(dt.month)
        dt_str = dt.strftime("%Y-%m-%d")
        for ch in VALID_CHANNELS:
            p = channel_params[ch]
            noise = float(rng.normal(1.0, 0.14))
            spend = round(max(0.0, p["daily_spend"] * season * noise), 2)
            # Q4 auction inflation raises CPM by ~18%
            cpm = p["cpm"] * (1.18 if dt.month >= 10 else 1.0) * float(rng.uniform(0.90, 1.12))
            impressions = int(max(0, round((spend / max(cpm, 0.5)) * 1000.0)))
            ctr = p["ctr"] * float(rng.uniform(0.82, 1.18))
            clicks = int(min(impressions, max(0, round(impressions * ctr))))

            rows.append(
                {
                    "spend_id": f"SPD-{spend_counter:05d}",
                    "spend_date": dt_str,
                    "acquisition_channel": ch,
                    "ad_spend": spend,
                    "impressions": impressions,
                    "clicks": clicks,
                }
            )
            spend_counter += 1

    return pd.DataFrame(rows)


def validate_embedded_signals(
    skus_df: pd.DataFrame,
    customers_df: pd.DataFrame,
    orders_df: pd.DataFrame,
    ad_spend_df: pd.DataFrame,
) -> dict[str, object]:
    """Audit all 4 mandatory business signals and data invariants."""
    merged = orders_df.merge(
        skus_df[["sku_id", "list_price", "base_cogs", "print_cost", "packaging_cost"]],
        on="sku_id",
        how="left",
    ).merge(
        customers_df[["customer_id", "signup_date", "acquisition_channel"]],
        on="customer_id",
        how="left",
    )
    enriched = compute_order_financials(merged)

    # 1. Temporal & domain invariants
    pre_signup = int((enriched["order_date"] < enriched["signup_date"]).sum())
    bad_clicks = int((ad_spend_df["clicks"] > ad_spend_df["impressions"]).sum())
    assert pre_signup == 0, f"Found {pre_signup} orders before customer signup_date!"
    assert bad_clicks == 0, f"Found {bad_clicks} ad spend rows with clicks > impressions!"

    # 2. Hidden Margin Leakage (25%-28% of SKUs loss-making)
    sku_agg = (
        enriched.groupby("sku_id", as_index=False)
        .agg(
            units=("quantity", "sum"),
            returned_units=("quantity", lambda s: s[enriched.loc[s.index, "is_returned"]].sum()),
            net_revenue=("net_revenue", "sum"),
            contribution_margin=("contribution_margin", "sum"),
        )
    )
    sku_agg["cm_pct"] = np.where(
        sku_agg["net_revenue"] > 0,
        sku_agg["contribution_margin"] / sku_agg["net_revenue"],
        np.nan,
    )
    sku_agg["return_rate"] = sku_agg["returned_units"] / sku_agg["units"]
    sku_agg["is_loss_making"] = sku_agg["contribution_margin"] < 0
    loss_ratio = float(sku_agg["is_loss_making"].mean())
    top30 = sku_agg.sort_values("units", ascending=False).head(30)
    top30_loss_ratio = float(top30["is_loss_making"].mean())
    loss_avg_ret = float(sku_agg.loc[sku_agg["is_loss_making"], "return_rate"].mean())

    # 3. Channel LTV Asymmetry (Organic Social 35%-40% higher repeat purchase freq than Meta Ads)
    cust_orders = (
        enriched.groupby(["acquisition_channel", "customer_id"], as_index=False)
        .agg(orders=("order_id", "nunique"), cm_ltv=("contribution_margin", "sum"))
    )
    ch_stats = (
        cust_orders.groupby("acquisition_channel")
        .agg(
            customers=("customer_id", "nunique"),
            avg_orders=("orders", "mean"),
            avg_cm_ltv=("cm_ltv", "mean"),
        )
    )
    org_vs_meta_orders = float(
        ch_stats.loc["Organic Social", "avg_orders"] / ch_stats.loc["Meta Ads", "avg_orders"]
    )
    org_vs_meta_ltv = float(
        ch_stats.loc["Organic Social", "avg_cm_ltv"] / ch_stats.loc["Meta Ads", "avg_cm_ltv"]
    )

    # 4. Q4 Seasonality (+45% to +60% vs. Q1/Q2 baseline)
    order_level = enriched[["order_id", "order_date"]].drop_duplicates()
    order_level["quarter"] = pd.to_datetime(order_level["order_date"]).dt.quarter
    q_counts = order_level.groupby("quarter")["order_id"].nunique()
    q1_q2_avg = (q_counts.get(1, 0) + q_counts.get(2, 0)) / 2.0
    q4_lift = float((q_counts.get(4, 0) - q1_q2_avg) / q1_q2_avg)

    # 5. Injected Margin Anomalies (3 target SKUs > 2.5 sigma below prior 30-day rolling mean)
    daily_sku = (
        enriched.groupby(["sku_id", "order_date"], as_index=False)
        .agg(net_revenue=("net_revenue", "sum"), contribution_margin=("contribution_margin", "sum"))
        .sort_values(["sku_id", "order_date"])
    )
    daily_sku["cm_pct"] = np.where(
        daily_sku["net_revenue"] > 0,
        daily_sku["contribution_margin"] / daily_sku["net_revenue"],
        np.nan,
    )
    daily_sku["roll_mean"] = (
        daily_sku.groupby("sku_id")["cm_pct"]
        .transform(lambda s: s.shift(1).rolling(30, min_periods=14).mean())
    )
    daily_sku["roll_std"] = (
        daily_sku.groupby("sku_id")["cm_pct"]
        .transform(lambda s: s.shift(1).rolling(30, min_periods=14).std(ddof=1))
    )
    daily_sku["z_score"] = np.where(
        daily_sku["roll_std"] > 1e-9,
        (daily_sku["cm_pct"] - daily_sku["roll_mean"]) / daily_sku["roll_std"],
        np.nan,
    )

    latest_day = daily_sku[daily_sku["order_date"] == "2025-12-31"]
    target_rows = latest_day[latest_day["sku_id"].isin(ANOMALY_TARGET_SKUS)]
    target_z = dict(zip(target_rows["sku_id"], target_rows["z_score"].round(2)))
    other_flagged = latest_day[
        (~latest_day["sku_id"].isin(ANOMALY_TARGET_SKUS))
        & (latest_day["z_score"] < ANOMALY_Z_THRESHOLD)
    ]

    checks = {
        "loss_making_sku_ratio": (0.25 <= loss_ratio <= 0.28, f"{loss_ratio:.1%} ({int(sku_agg['is_loss_making'].sum())}/{len(sku_agg)})"),
        "top30_loss_making_ratio": (0.25 <= top30_loss_ratio <= 0.28, f"{top30_loss_ratio:.1%} ({int(top30['is_loss_making'].sum())}/30)"),
        "loss_sku_return_rate": (0.15 <= loss_avg_ret <= 0.22, f"{loss_avg_ret:.1%}"),
        "organic_vs_meta_repeat_freq": (1.35 <= org_vs_meta_orders <= 1.40, f"{org_vs_meta_orders:.3f}x (+{(org_vs_meta_orders - 1) * 100:.1f}%), CM-LTV {org_vs_meta_ltv:.2f}x"),
        "q4_seasonality_lift": (0.45 <= q4_lift <= 0.60, f"+{q4_lift * 100:.1f}% (Q4={q_counts.get(4, 0)} vs Q1/Q2 avg={q1_q2_avg:.0f})"),
        "injected_3_anomalies_dec31": (
            len(target_rows) == 3 and all(z < CRITICAL_Z_THRESHOLD for z in target_z.values()),
            f"targets={target_z}, other_flagged_lt_neg2={len(other_flagged)}",
        ),
    }

    print("\n=== Synthetic Data Embedded Signal Audit ===")
    all_passed = True
    for name, (passed, detail) in checks.items():
        badge = "PASS" if passed else "FAIL"
        print(f"  [{badge}] {name}: {detail}")
        if not passed:
            all_passed = False

    print(
        f"\nRow counts: dim_sku={len(skus_df)}, dim_customer={len(customers_df)}, "
        f"fact_orders={len(orders_df)}, fact_ad_spend={len(ad_spend_df)}"
    )
    print(f"Distinct orders: {orders_df['order_id'].nunique()}")
    print(f"Total gross_revenue: ${enriched['gross_revenue'].sum():,.2f}")
    print(f"Total net_revenue:   ${enriched['net_revenue'].sum():,.2f}")
    print(f"Total CM:            ${enriched['contribution_margin'].sum():,.2f}")
    print(f"Blended CM%:         {enriched['contribution_margin'].sum() / enriched['net_revenue'].sum():.2%}")

    if not all_passed:
        raise RuntimeError("One or more mandatory embedded business signal checks FAILED!")

    return {
        "loss_ratio": loss_ratio,
        "loss_avg_return_rate": loss_avg_ret,
        "org_vs_meta_orders": org_vs_meta_orders,
        "org_vs_meta_ltv": org_vs_meta_ltv,
        "q4_lift": q4_lift,
        "target_z": target_z,
        "other_flagged_count": int(len(other_flagged)),
    }


def main() -> None:
    """CLI entrypoint to regenerate deterministic CSVs into ``data/raw/``."""
    parser = argparse.ArgumentParser(description="Generate deterministic POD e-commerce datasets.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=get_repo_root() / "data" / "raw",
        help="Destination folder for generated CSV files.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Validate existing CSVs in --output-dir without regenerating them.",
    )
    args = parser.parse_args()

    out_dir: Path = args.output_dir
    if args.verify_only:
        skus_df = pd.read_csv(out_dir / "dim_sku.csv")
        customers_df = pd.read_csv(out_dir / "dim_customer.csv")
        orders_df = pd.read_csv(out_dir / "fact_orders.csv")
        ad_spend_df = pd.read_csv(out_dir / "fact_ad_spend.csv")
        validate_embedded_signals(skus_df, customers_df, orders_df, ad_spend_df)
        return

    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    rng = np.random.default_rng(RANDOM_SEED)
    fake = Faker()
    fake.seed_instance(RANDOM_SEED)

    out_dir.mkdir(parents=True, exist_ok=True)

    suppliers_df = generate_suppliers()
    skus_df = generate_skus(rng, suppliers_df)
    customers_df = generate_customers(rng, fake, n_customers=2500)
    orders_df = generate_orders(rng, skus_df, suppliers_df, customers_df)
    ad_spend_df = generate_ad_spend(rng)

    validate_embedded_signals(skus_df, customers_df, orders_df, ad_spend_df)

    # Write with Unix LF line endings for cross-OS determinism (Windows vs Linux CI)
    tables = {
        "dim_supplier.csv": suppliers_df,
        "dim_sku.csv": skus_df,
        "dim_customer.csv": customers_df,
        "fact_orders.csv": orders_df,
        "fact_ad_spend.csv": ad_spend_df,
    }
    for filename, df in tables.items():
        path = out_dir / filename
        df.to_csv(path, index=False, lineterminator="\n")
        print(f"Wrote {path} ({len(df)} rows)")


if __name__ == "__main__":
    main()
