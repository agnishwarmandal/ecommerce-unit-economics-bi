# Project Specification: E-Commerce Unit Economics & Profitability Command Center

## 1. Business Context & Project Objective
This project is an end-to-end Business Intelligence and Data Analytics simulation for a direct-to-consumer (D2C) customized Print-on-Demand (POD) apparel brand. Traditional e-commerce dashboards focus on top-line GMV and revenue, masking hidden profit erosion caused by custom printing surcharges, free-shipping leakage, unrecoverable COGS on returned custom items, payment/platform fees, and inefficient paid-ad spend.

The system must solve five concrete executive problems:
1. **True SKU Unit Economics:** Measure net contribution margin per SKU after every variable cost, exposing high-volume, loss-making products.
2. **Marketing Efficiency (CAC vs. LTV):** Quantify acquisition cost, customer lifetime value, LTV:CAC ratio, and CAC payback period by channel.
3. **Proactive Margin Monitoring:** Automatically detect statistically significant daily margin drops (>2σ below a 30-day rolling baseline) and trigger Slack alerts.
4. **Statistical Repricing Validation:** Empirically validate a repricing experiment on loss-making SKUs using rigorous hypothesis testing before full rollout.
5. **Self-Service Executive BI & Decision Simulation:** Provide a clean PostgreSQL Star Schema and Power BI DAX/RLS kit enabling executives to simulate price, return-rate, and COGS changes live.

## 2. Tech Stack & Zero-Cost Constraints
- **Language & Analytics:** Python 3.11/3.12 (`pandas`, `numpy`, `scipy`, `sqlalchemy`, `psycopg2-binary`, `faker`, `python-dotenv`, `requests`, `matplotlib`, `pytest`)
- **Data Warehouse:** PostgreSQL (cloud-hosted free tier on Neon or Supabase, read via `DATABASE_URL` in `.env`)
- **BI & Visualization:** Power BI Desktop (DAX, Power Query, What-If Parameters, Row-Level Security)
- **Automation & Alerting:** GitHub Actions (daily scheduled runs) + Slack Incoming Webhook (with `--dry-run` local fallback)
- **Strict Constraints:** 100% free/open-source stack; zero hardcoded secrets; `.env` and raw CSVs must be gitignored; all code must be modular, type-hinted, documented with docstrings, and reproducible.

## 3. Repository Structure
- `data/raw/` — Synthetic source CSVs (gitignored, regenerated deterministically)
- `data/processed/` — Cleaned local Parquet/CSV exports for offline fallback/testing (gitignored)
- `sql/schema.sql` — PostgreSQL Star Schema DDL (tables, PKs, FKs, indexes)
- `sql/kpi_views.sql` — Production SQL analytical views (CTEs & window functions)
- `src/generate_data.py` — Deterministic synthetic dataset generator (`seed=42`)
- `src/etl_pipeline.py` — Idempotent ETL + automated data quality checks
- `src/anomaly_detector.py` — 30-day rolling 2σ SKU margin anomaly detector + Slack Block Kit alerter
- `src/ab_pricing_analysis.py` — SciPy A/B repricing statistical validator + 2-panel chart generator
- `tests/test_etl.py` — Pytest suite covering financial math, data quality, anomaly logic, and SRM checks
- `powerbi/dax_measures.dax` — Copy-paste DAX library (KPIs, time intelligence, What-If simulator, conditional formatting, RLS)
- `docs/data_dictionary.md` — Notion-ready metric glossary, table grain, and refresh cadence
- `docs/assets/` — Generated PNG charts, Slack alert preview JSON/screenshots, Power BI screenshots
- `.github/workflows/daily_pipeline.yml` — Scheduled CI/CD workflow (pytest -> ETL -> anomaly detection)
- `README.md` — Executive recruiter-facing documentation with Mermaid architecture diagram

## 4. Synthetic Data Generation Rules (`src/generate_data.py`)
Generate 12 months of realistic data (2025-01-01 to 2025-12-31) with fixed `seed=42`:
1. `dim_sku.csv` (~60 SKUs across 4 categories: `Hoodies`, `Graphic Tees`, `Tote Bags`, `Sweatshirts`):
   - Columns: `sku_id`, `sku_name`, `category`, `list_price`, `base_cogs`, `print_cost`, `packaging_cost`, `supplier_id`
2. `dim_supplier.csv` (4 POD fulfillment partners):
   - Columns: `supplier_id`, `supplier_name`, `region`, `sla_target_days`, `shipping_surcharge_base`
3. `dim_customer.csv` (~2,500 customers):
   - Columns: `customer_id`, `signup_date`, `acquisition_channel` (`Meta Ads`, `Google Ads`, `Organic Social`, `Email/Referral`), `country`
4. `fact_orders.csv` (~20,000 order line items):
   - Columns: `order_line_id`, `order_id`, `order_date`, `customer_id`, `sku_id`, `supplier_id`, `quantity`, `discount_amount`, `shipping_charged`, `actual_shipping_cost`, `platform_fee_pct`, `is_returned`, `return_shipping_cost`, `actual_fulfillment_days`
5. `fact_ad_spend.csv` (daily spend across 365 days per channel):
   - Columns: `spend_id`, `spend_date`, `acquisition_channel`, `ad_spend`, `impressions`, `clicks`

### Embedded Realistic Business Signals (Mandatory)
- **Hidden Margin Leakage:** 25%–28% of high-volume SKUs must be subtly net-margin negative due to elevated return rates (15%–22%), multi-color print surcharges, and free-shipping subsidies.
- **Channel LTV Asymmetry:** Customers acquired via `Organic Social` must exhibit 35%–40% higher repeat purchase frequency (higher LTV) than `Meta Ads` customers.
- **Seasonality:** Realistic Q4 (Oct–Dec) order volume spike (+45%–60% vs. Q1/Q2 baseline).
- **Injected Margin Anomalies:** In the final 14 days of December 2025, inject sudden cost/return spikes on 3 specific SKUs causing their daily contribution margin % to drop >2.5σ below their prior 30-day rolling mean.

## 5. Exact Financial & Unit-Economics Formulas (Single Source of Truth)
Every Python script, SQL view, Pytest check, and Power BI DAX measure must enforce these exact formulas:
- `gross_revenue = quantity * list_price`
- `order_revenue_after_discount = gross_revenue - discount_amount`
- `net_revenue = CASE WHEN is_returned THEN 0 ELSE order_revenue_after_discount END`
- `total_cogs = quantity * (base_cogs + print_cost + packaging_cost)` *(Note: custom POD garments cannot be resold upon return, so COGS is still incurred even when `is_returned = TRUE`.)*
- `net_fulfillment_cost = (actual_shipping_cost - shipping_charged) + (CASE WHEN is_returned THEN return_shipping_cost ELSE 0 END)`
- `platform_fee = order_revenue_after_discount * platform_fee_pct`
- `contribution_margin = net_revenue - total_cogs - net_fulfillment_cost - platform_fee`
- `contribution_margin_pct = contribution_margin / NULLIF(net_revenue, 0)`
- `margin_status`:
  - `< 0%` -> `'Loss-Making'`
  - `0% to < 15%` -> `'Low Margin (<15%)'`
  - `>= 15%` -> `'Healthy'`

## 6. Star Schema & Analytical SQL Views
### `sql/schema.sql`
- `dim_date` (`date_key` PK, `full_date`, `year`, `quarter`, `month`, `month_name`, `week_of_year`, `is_weekend`)
- `dim_sku` (`sku_id` PK), `dim_supplier` (`supplier_id` PK), `dim_customer` (`customer_id` PK)
- `fact_orders` (`order_line_id` PK, FKs to `dim_date`, `dim_sku`, `dim_supplier`, `dim_customer`, plus all computed financial columns)
- `fact_ad_spend` (`spend_id` PK, FK to `dim_date`)
- B-tree indexes on `order_date`, `sku_id`, `customer_id`, `supplier_id`, and `spend_date`.

### `sql/kpi_views.sql`
1. `vw_sku_unit_economics`: SKU-level orders, units, gross/net revenue, COGS, fulfillment, platform fees, return rate %, contribution margin, margin %, `margin_status`, and `DENSE_RANK()` by revenue.
2. `vw_daily_margin_waterfall`: Daily financial bridge (`gross_revenue`, `discounts`, `return_loss`, `net_revenue`, `total_cogs`, `net_fulfillment_cost`, `platform_fee`, `contribution_margin`) + 30-day rolling average contribution margin using SQL window frames.
3. `vw_channel_cac_ltv`: Channel-level `total_ad_spend`, `new_customers`, `cac`, `avg_customer_ltv`, `ltv_to_cac_ratio`, and `cac_payback_months`.
4. `vw_supplier_sla_compliance`: Supplier-level `total_shipments`, `avg_fulfillment_days`, `sla_target_days`, `sla_breach_rate_pct`, and `avg_shipping_surcharge`.

## 7. Anomaly Detection, A/B Pricing Test, CI/CD & BI Kit
- **`src/anomaly_detector.py`:** Computes per-SKU 30-day rolling mean and std of daily `contribution_margin_pct`; flags latest-day SKUs with `z_score < -2.0`; outputs Slack Block Kit JSON; supports `--dry-run` (saves `docs/assets/sample_slack_alert.json`) and `--local` (reads `data/processed/`).
- **`src/ab_pricing_analysis.py`:** Simulates a 30-day randomized pricing experiment on loss-making SKUs (Control: list price vs. Variant: +12% price with realistic -4% conversion elasticity). Runs SRM Chi-Square (`p < 0.01`), conversion z-test, Welch's t-test + Mann-Whitney U test on contribution margin per visitor, and 10,000-iteration bootstrap 95% CI. Prints `SHIP / HOLD / ROLLBACK` decision + projected annual profit impact and saves a 2-panel chart to `docs/assets/ab_pricing_results.png`.
- **`tests/test_etl.py` & `.github/workflows/daily_pipeline.yml`:** 5 focused pytest unit tests (margin math including unrecovered POD return COGS, loss-making classification, anomaly z-score detection, DQ duplicate/null rejection, SRM imbalance flag) + daily 06:00 UTC GitHub Actions workflow using `DATABASE_URL` and `SLACK_WEBHOOK_URL` secrets.
- **`powerbi/dax_measures.dax` & `docs/data_dictionary.md`:** Production DAX measures (P&L, GMROI, CAC Payback, MoM growth, 30-day rolling margin, What-If Pricing/Return/COGS simulator, conditional formatting HEX colors, Category Manager RLS filter) + Notion-ready Data Dictionary + recruiter `README.md` with Mermaid architecture diagram.