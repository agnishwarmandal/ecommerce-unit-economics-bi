# Data Dictionary & Metric Glossary

> **Notion Import Tip:** Paste this file directly into a Notion page — all Markdown tables, callout blockquotes, and headings convert natively.

## 1. Data Lineage & Refresh Cadence

| Stage | Source / Artifact | Refresh Cadence | Mode |
| :--- | :--- | :--- | :--- |
| Synthetic Source | `data/raw/*.csv` (`src/generate_data.py`, `seed=42`) | Daily 06:00 UTC (CI) or on-demand | Deterministic regeneration |
| Offline Staging | `data/processed/*.parquet` + `*.csv` | On every ETL run | Local fallback for testing & BI |
| Cloud Warehouse | PostgreSQL Star Schema (`sql/schema.sql`) | Daily 06:00 UTC (GitHub Actions) | Transactional `INSERT ... ON CONFLICT DO UPDATE` |
| Analytical Views | 4 PostgreSQL views (`sql/kpi_views.sql`) | Auto-refreshed inside ETL transaction | `DROP VIEW IF EXISTS` + `CREATE VIEW` |
| Anomaly Alerts | `src/anomaly_detector.py` → Slack Block Kit | Daily 06:00 UTC (post-ETL) | `--dry-run` JSON or live webhook |
| Executive BI | Power BI Desktop (`powerbi/dax_measures.dax`) | Scheduled Import refresh | Direct PostgreSQL SSL connector |

**Analytical Period:** `2025-01-01` to `2025-12-31` (365 calendar days). All rolling windows, anomaly checks, and customer tenures anchor to `MAX(order_date)` rather than wall-clock `CURRENT_DATE`.

---

## 2. Executive Metric Glossary (Single Source of Truth)

| Metric | Exact Formula | Unit / Type | Source SQL / DAX | Business Meaning & Caveats |
| :--- | :--- | :--- | :--- | :--- |
| **Gross Revenue** | `quantity * list_price` | USD (`NUMERIC(12,2)`) | `fact_orders.gross_revenue` / `[Gross Revenue]` | Pre-discount, pre-return sticker value. |
| **Order Revenue After Discount** | `gross_revenue - discount_amount` | USD (`NUMERIC(12,2)`) | `fact_orders.order_revenue_after_discount` | Actual amount billed for product before shipping & return adjustments. |
| **Net Revenue** | `0` if `is_returned = TRUE` else `order_revenue_after_discount` | USD (`NUMERIC(12,2)`) | `fact_orders.net_revenue` / `[Net Revenue]` | Realized product revenue after discounts and returns. |
| **Total COGS** | `quantity * (base_cogs + print_cost + packaging_cost)` | USD (`NUMERIC(12,2)`) | `fact_orders.total_cogs` / `[Total COGS]` | **Unrecovered on POD returns:** custom-printed garments cannot be restocked/resold. |
| **Net Fulfillment Cost** | `(actual_shipping_cost - shipping_charged) + (return_shipping_cost if is_returned else 0)` | USD (`NUMERIC(12,2)`) | `fact_orders.net_fulfillment_cost` | Net shipping subsidy (carrier cost minus customer charge) plus reverse logistics. |
| **Platform Fee** | `order_revenue_after_discount * platform_fee_pct` | USD (`NUMERIC(12,2)`) | `fact_orders.platform_fee` / `[Platform Fees]` | Charged on **pre-return** discounted revenue (most payment processors do not refund processing fees). |
| **Contribution Margin (CM)** | `net_revenue - total_cogs - net_fulfillment_cost - platform_fee` | USD (`NUMERIC(12,2)`) | `fact_orders.contribution_margin` | True variable-profit dollars left to cover fixed overhead and marketing CAC. |
| **Contribution Margin %** | `contribution_margin / NULLIF(net_revenue, 0)` | Ratio (`NUMERIC(10,6)`) | `vw_sku_unit_economics` / `[Contribution Margin %]` | Returns `NULL`/`BLANK` when `net_revenue = 0` (100% returned). Aggregates always use **ratio-of-sums**, never `AVG(cm_pct)`. |
| **Margin Status** | `< 0` → `Loss-Making`; `0 to < 0.15` → `Low Margin (<15%)`; `>= 0.15` → `Healthy` | Text enum | `fact_orders.margin_status` / `[Margin Status]` | Explicit rule: `net_revenue = 0` with `CM < 0` maps to **`Loss-Making`**, never falls through to `Healthy`. |
| **Return Rate %** | `100.0 * SUM(returned_units) / NULLIF(SUM(units), 0)` | % | `vw_sku_unit_economics.return_rate_pct` | Unit-weighted return rate (avoids bias from multi-unit orders). |
| **CAC** | `SUM(ad_spend) / NULLIF(COUNT(DISTINCT new_customers), 0)` | USD | `vw_channel_cac_ltv.cac` / `[CAC]` | Cost to acquire one customer in a channel; computed via isolated CTEs to prevent fan-out. |
| **Customer LTV (CM-based)** | `SUM(contribution_margin) / NULLIF(new_customers, 0)` | USD | `vw_channel_cac_ltv.avg_customer_ltv` | Cumulative variable profit per acquired customer (gold-standard vs. inflated revenue LTV). |
| **LTV:CAC Ratio** | `avg_customer_ltv / NULLIF(cac, 0)` | Multiple (`x`) | `vw_channel_cac_ltv.ltv_to_cac_ratio` | Unit-economics payback efficiency (`>= 3.0x` benchmark healthy D2C). |
| **CAC Payback (Months)** | `cac / NULLIF(avg_monthly_cm_per_customer, 0)` | Months | `vw_channel_cac_ltv.cac_payback_months` | Returns `NULL` when monthly CM ≤ 0. |
| **SLA Breach Rate %** | `100.0 * breaches / NULLIF(total_order_lines, 0)` | % | `vw_supplier_sla_compliance` | % of order lines where `actual_fulfillment_days > sla_target_days`. |
| **Anomaly Z-Score** | `(daily_cm_pct - rolling_30d_mean) / rolling_30d_std` | Std devs (`σ`) | `src/anomaly_detector.py` | Prior 30-day rolling window strictly shifted by 1 day (`shift(1)`) to prevent anomaly leakage. |

---

## 3. Star Schema Tables (`sql/schema.sql`)

### `dim_date` — Grain: 1 row per calendar day (365 rows)

| Column | Type | Key / Constraint | Description |
| :--- | :--- | :--- | :--- |
| `date_key` | `INTEGER` | PK | Surrogate key in `YYYYMMDD` format (e.g., `20251231`). |
| `full_date` | `DATE` | `NOT NULL UNIQUE` | Natural calendar date referenced by fact tables. |
| `year` | `SMALLINT` | `NOT NULL` | Calendar year (`2025`). |
| `quarter` | `SMALLINT` | `CHECK (1..4)` | Calendar quarter (`1`–`4`). |
| `month` | `SMALLINT` | `CHECK (1..12)` | Month number (`1`–`12`), used to sort `month_name`. |
| `month_name` | `VARCHAR(12)` | `NOT NULL` | Full month name (`January`–`December`). |
| `week_of_year` | `SMALLINT` | `CHECK (1..53)` | ISO week number. |
| `is_weekend` | `BOOLEAN` | `NOT NULL` | `TRUE` for Saturday/Sunday. |

### `dim_supplier` — Grain: 1 row per POD fulfillment partner (4 rows)

| Column | Type | Key / Constraint | Description |
| :--- | :--- | :--- | :--- |
| `supplier_id` | `VARCHAR(16)` | PK | Unique supplier code (`SUP-01`..`SUP-04`). |
| `supplier_name` | `VARCHAR(100)` | `NOT NULL` | Fulfillment partner display name. |
| `region` | `VARCHAR(50)` | `NOT NULL` | Operating region (`North America`, `Europe`, `APAC`). |
| `sla_target_days` | `INTEGER` | `CHECK (> 0)` | Contracted fulfillment turnaround SLA in days. |
| `shipping_surcharge_base` | `NUMERIC(10,2)` | `CHECK (>= 0)` | Base carrier surcharge per shipment. |

### `dim_sku` — Grain: 1 row per product SKU (60 rows)

| Column | Type | Key / Constraint | Description |
| :--- | :--- | :--- | :--- |
| `sku_id` | `VARCHAR(16)` | PK | Unique SKU identifier (`SKU-001`..`SKU-060`). |
| `sku_name` | `VARCHAR(120)` | `NOT NULL` | Product display name. |
| `category` | `VARCHAR(40)` | `NOT NULL` | One of: `Hoodies`, `Graphic Tees`, `Tote Bags`, `Sweatshirts`. |
| `list_price` | `NUMERIC(10,2)` | `CHECK (> 0)` | Standard retail price before discounts. |
| `base_cogs` | `NUMERIC(10,2)` | `CHECK (>= 0)` | Blank apparel garment cost per unit. |
| `print_cost` | `NUMERIC(10,2)` | `CHECK (>= 0)` | Custom printing surcharge per unit (higher on multi-color prints). |
| `packaging_cost` | `NUMERIC(10,2)` | `CHECK (>= 0)` | Poly-mailer/insert packaging cost per unit. |
| `supplier_id` | `VARCHAR(16)` | FK → `dim_supplier` | Primary POD fulfillment partner for the SKU. |

### `dim_customer` — Grain: 1 row per customer (2,500 rows)

| Column | Type | Key / Constraint | Description |
| :--- | :--- | :--- | :--- |
| `customer_id` | `VARCHAR(20)` | PK | Unique customer identifier (`CUST-00001`..`CUST-02500`). |
| `signup_date` | `DATE` | FK → `dim_date` | Customer acquisition date (`<= order_date` enforced by DQ gate). |
| `acquisition_channel` | `VARCHAR(40)` | `NOT NULL` | `Meta Ads`, `Google Ads`, `Organic Social`, or `Email/Referral`. |
| `country` | `VARCHAR(60)` | `NOT NULL` | Customer country (`United States`, `Canada`, `United Kingdom`, `Germany`, `Australia`). |

### `fact_orders` — Grain: 1 row per order line item (20,373 rows; 12,615 distinct orders)

| Column | Type | Key / Constraint | Description |
| :--- | :--- | :--- | :--- |
| `order_line_id` | `VARCHAR(24)` | PK | Unique line item identifier (`OL-000001`...). |
| `order_id` | `VARCHAR(24)` | Indexed | Parent order ID (1–3 lines per order). |
| `order_date` | `DATE` | FK → `dim_date`, Indexed | Purchase date (`2025-01-01`..`2025-12-31`). |
| `customer_id` | `VARCHAR(20)` | FK → `dim_customer`, Indexed | Purchasing customer. |
| `sku_id` | `VARCHAR(16)` | FK → `dim_sku`, Indexed | Purchased SKU. |
| `supplier_id` | `VARCHAR(16)` | FK → `dim_supplier`, Indexed | Fulfilling POD supplier. |
| `quantity` | `INTEGER` | `CHECK (> 0)` | Units ordered on this line. |
| `discount_amount` | `NUMERIC(12,2)` | `CHECK (>= 0)` | Line-level promo discount (`<= gross_revenue`). |
| `shipping_charged` | `NUMERIC(10,2)` | `CHECK (>= 0)` | Allocated customer-paid shipping fee (`0` for free-shipping orders). |
| `actual_shipping_cost` | `NUMERIC(10,2)` | `CHECK (>= 0)` | Actual carrier outbound shipping cost allocated to line. |
| `platform_fee_pct` | `NUMERIC(6,4)` | `CHECK (0..0.50)` | Payment/platform fee rate (e.g., `0.0290` = 2.9%). |
| `is_returned` | `BOOLEAN` | `NOT NULL` | `TRUE` if line item was returned/refunded. |
| `return_shipping_cost` | `NUMERIC(10,2)` | `CHECK (>= 0)` | Reverse-logistics label cost incurred when `is_returned = TRUE`. |
| `actual_fulfillment_days` | `INTEGER` | `CHECK (> 0)` | Actual days from order placement to carrier handoff. |
| `list_price`, `base_cogs`, `print_cost`, `packaging_cost` | `NUMERIC(10,2)` | Snapshot | Unit cost snapshot at order time preserving historical P&L accuracy. |
| `gross_revenue` .. `contribution_margin` | `NUMERIC(12,2)` | Derived | Computed via `src/metrics.py` (see Section 2 glossary). |
| `contribution_margin_pct` | `NUMERIC(10,6)` | Nullable | `NULL` when `net_revenue = 0` (never literal PostgreSQL `'NaN'`). |
| `margin_status` | `VARCHAR(24)` | `CHECK` enum | `Loss-Making`, `Low Margin (<15%)`, or `Healthy`. |

### `fact_ad_spend` — Grain: 1 row per `(spend_date, acquisition_channel)` (1,460 rows)

| Column | Type | Key / Constraint | Description |
| :--- | :--- | :--- | :--- |
| `spend_id` | `VARCHAR(24)` | PK | Unique daily channel spend row (`SPD-00001`...). |
| `spend_date` | `DATE` | FK → `dim_date`, Indexed | Calendar date (`2025-01-01`..`2025-12-31`). |
| `acquisition_channel` | `VARCHAR(40)` | `UNIQUE (spend_date, acquisition_channel)` | Channel attribution label matching `dim_customer`. |
| `ad_spend` | `NUMERIC(12,2)` | `CHECK (>= 0)` | Daily marketing expenditure (USD). |
| `impressions` | `INTEGER` | `CHECK (>= 0)` | Daily ad impressions. |
| `clicks` | `INTEGER` | `CHECK (<= impressions)` | Daily ad clicks. |

---

## 4. Analytical SQL Views (`sql/kpi_views.sql`)

| View Name | Grain (Rows) | Purpose |
| :--- | :--- | :--- |
| `vw_sku_unit_economics` | 1 row per `sku_id` (60) | Full SKU P&L, return rate %, `margin_status`, and `DENSE_RANK()` by net & gross revenue. |
| `vw_daily_margin_waterfall` | 1 row per calendar day (365) | Daily financial bridge (`gross - discounts - return_loss = net`) + 30-day rolling avg CM & margin %. |
| `vw_channel_cac_ltv` | 1 row per `acquisition_channel` (4) | Fan-out-free CAC, CM-based LTV, revenue LTV, LTV:CAC ratio, and CAC payback months. |
| `vw_supplier_sla_compliance` | 1 row per `supplier_id` (4) | Shipments, avg fulfillment days, SLA breach rate %, and avg net shipping subsidy. |
