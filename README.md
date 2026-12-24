# E-Commerce Unit Economics & Profitability Command Center

[![Daily Unit Economics Pipeline](https://github.com/agnishwarmandal/ecommerce-unit-economics-bi/actions/workflows/daily_pipeline.yml/badge.svg)](https://github.com/agnishwarmandal/ecommerce-unit-economics-bi/actions/workflows/daily_pipeline.yml)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://ecommerce-unit-economics-bi.streamlit.app)
[![Notion Data Dictionary](https://img.shields.io/badge/Notion-Data_Dictionary-000000?logo=notion&logoColor=white)](https://ahead-glade-a56.notion.site/E-Commerce-Unit-Economics-Data-Dictionary-9fb1f37205a7833d8fd78161efc1dbf6)

**Live Links:** [Interactive Streamlit App](https://ecommerce-unit-economics-bi.streamlit.app) · [Published Notion Data Dictionary](https://ahead-glade-a56.notion.site/E-Commerce-Unit-Economics-Data-Dictionary-9fb1f37205a7833d8fd78161efc1dbf6) · [Power BI Workbook (`ecommerce_margin_command_center.pbix`)](powerbi/ecommerce_margin_command_center.pbix)

An end-to-end Business Intelligence, Data Engineering, and Statistical Experimentation platform for a D2C customized **Print-on-Demand (POD)** apparel brand. Instead of vanity top-line GMV, this system measures **true SKU contribution margin** after printing surcharges, free-shipping subsidies, payment processing fees, and **unrecovered COGS on returned custom garments**.

---

## Executive Impact & Key Verified Findings

All figures below are deterministically reproduced from `seed=42` (`2025-01-01` to `2025-12-31`, **20,373 order lines** across **12,615 orders**, **60 SKUs**, **2,500 customers**, **4 suppliers**):

| Business Problem | Key Quantified Finding | Actionable Outcome |
| :--- | :--- | :--- |
| **Hidden Margin Leakage** | **16 of 60 SKUs (26.7%)** are net-margin negative (including **8 of top-30 high-volume SKUs = 26.7%**), driven by **18.8%** avg return rates, multi-color print surcharges, and free-shipping subsidies. | Full SKU P&L ranks bleeders immediately (`vw_sku_unit_economics`). |
| **Marketing Efficiency (CAC vs. LTV)** | **Organic Social** delivers **+36.5% higher repeat purchase frequency** and **1.43× higher CM-LTV** than **Meta Ads** (`LTV:CAC` **4.05×** / **1.85 mo** payback vs. Meta's **1.04×** / **7.34 mo** payback). | Shift paid budget away from compressed Meta Ads toward Organic & Email/Referral (**6.95×** LTV:CAC). |
| **Q4 Seasonality & Supplier Risk** | Q4 order volume surges **+57.1%** (4,198 orders vs. 2,672 Q1/Q2 avg). APAC supplier `SUP-04 NovaInk Direct` breaches SLAs **29.22%** of the time with an **$8.65** avg shipping subsidy/line. | Rebalance Q4 volume toward `SUP-01 ApexPrint US East` (**6.05%** breach rate). |
| **Proactive Margin Monitoring** | 30-day rolling `2σ` detector caught **7 SKU anomalies** on `2025-12-31` (**5 CRITICAL**, **-$473.19** daily delta), including all 3 injected shocks (`SKU-001` **-8.09σ**, `SKU-016` **-7.86σ**, `SKU-046` **-7.51σ**) plus 1 caught 100%-returned loss day (`SKU-026`). | Automated daily Slack Block Kit alert (`docs/assets/sample_slack_alert.json`). |
| **A/B Repricing Validation** | Testing **+12% price** (with `-4%` CVR elasticity) on the 16 loss-making SKUs across **80,000 sessions** improved CM/order from **-$7.49 → -$3.90** (`+$0.1292`/visitor; Welch `p = 2.20e-05`, Mann-Whitney `p = 0.0097`, 10k Bootstrap 95% CI `[$0.0700, $0.1904]`, SRM PASS `p = 0.0692`). | **SHIP** — projected **$125,779/yr** incremental contribution margin (95% CI: **$68,142–$185,369**). |

### Portfolio P&L Snapshot (FY 2025)
- **Gross Revenue:** `$1,099,231.38` | **Net Revenue:** `$954,001.20` | **Contribution Margin:** `$335,900.67` (**35.21%** blended CM%)
- **Returned Order Lines:** `2,000` (unrecovered POD garment COGS & pre-return payment fees strictly enforced)

---

## System Architecture

```mermaid
flowchart LR
    GEN["src/generate_data.py (seed=42)"] --> RAW["data/raw/*.csv (gitignored)"]
    RAW --> ETL["src/etl_pipeline.py + DQ Gates"]
    METRICS["src/metrics.py (Single Source of Truth)"] --> ETL
    METRICS --> AB["src/ab_pricing_analysis.py"]
    ETL --> PROC["data/processed/* (Parquet + CSV)"]
    ETL --> PG["PostgreSQL Star Schema (Neon / Supabase)"]
    PG --> VIEWS["sql/kpi_views.sql (4 Views)"]
    VIEWS --> ANOM["src/anomaly_detector.py (30d 2-sigma)"]
    PROC -. "--local mode" .-> ANOM
    ANOM --> SLACK["Slack Block Kit / --dry-run JSON"]
    VIEWS --> PBI["Power BI (DAX, What-If, RLS)"]
    PROC --> AB
    AB --> PNG["docs/assets/ab_pricing_results.png"]
    GHA["GitHub Actions (06:00 UTC Daily)"] --> TEST["pytest tests/test_etl.py"]
    TEST --> ETL
    ETL --> ANOM
```

---

## A/B Repricing Validation Results

![A/B Repricing Experiment Validation — Loss-Making POD SKUs](docs/assets/ab_pricing_results.png)

*Generated reproducibly via `python src/ab_pricing_analysis.py --local` (metrics saved in [`docs/assets/ab_pricing_summary.json`](docs/assets/ab_pricing_summary.json)).*

---

## Anomaly Detection & Live Slack Alerts

The 30-day rolling `2σ` detector (`src/anomaly_detector.py`) monitors daily SKU contribution margin % against a strictly shifted (`shift(1)`) rolling baseline and flags statistically significant drops (plus catastrophic 100%-returned zero-revenue loss days).

![Live Slack Block Kit Margin Anomaly Alert](docs/assets/slack_alert_live.png)

*Live Block Kit alert delivered from Neon PostgreSQL to Slack (`HTTP 200`). Sample JSON payload: [`docs/assets/sample_slack_alert.json`](docs/assets/sample_slack_alert.json).*

---

## Repository Structure

| Path | Description |
| :--- | :--- |
| [`app.py`](app.py) | Live 4-tab Streamlit + Plotly executive dashboard (Neon PostgreSQL + Parquet fallback + RLS switcher) |
| [`src/metrics.py`](src/metrics.py) | Single source of truth for Section 5 unit-economics formulas & DB URL/SSL normalization |
| [`src/generate_data.py`](src/generate_data.py) | Deterministic synthetic data generator (`seed=42`) with built-in signal audit |
| [`src/etl_pipeline.py`](src/etl_pipeline.py) | Automated DQ gates, offline Parquet/CSV export, idempotent PostgreSQL upsert & auto view refresh |
| [`src/anomaly_detector.py`](src/anomaly_detector.py) | Shift-1 30-day rolling `2σ` detector (handles 100%-returned loss days) + Slack Block Kit alerter |
| [`src/ab_pricing_analysis.py`](src/ab_pricing_analysis.py) | SciPy SRM, z-test, Welch's t, Mann-Whitney U, 10k sparse bootstrap & 2-panel Matplotlib chart |
| [`sql/schema.sql`](sql/schema.sql) | Idempotent PostgreSQL Star Schema DDL (6 tables, PKs/FKs, CHECK constraints, 6 B-tree indexes) |
| [`sql/kpi_views.sql`](sql/kpi_views.sql) | 4 analytical SQL views (CTEs, window frames, `NULLIF` guards, zero fan-out) |
| [`tests/test_etl.py`](tests/test_etl.py) | 5 focused in-memory pytest unit tests (margin math, classification, anomaly, DQ, SRM) |
| [`.github/workflows/daily_pipeline.yml`](.github/workflows/daily_pipeline.yml) | Daily 06:00 UTC GitHub Actions pipeline (`pytest -> generate -> ETL -> anomaly alert`) |
| [`powerbi/ecommerce_margin_command_center.pbix`](powerbi/ecommerce_margin_command_center.pbix) | Completed 4-page Power BI Desktop workbook (connected to Neon Star Schema, What-If & RLS) |
| [`powerbi/dax_measures.dax`](powerbi/dax_measures.dax) | Copy-paste Power BI DAX, Power Query (M), What-If Simulator, conditional formatting & RLS |
| [`docs/data_dictionary.md`](docs/data_dictionary.md) | Notion-ready metric glossary, table grain catalog & refresh cadence |
| [`docs/PROJECT_SPEC.md`](docs/PROJECT_SPEC.md) | Original project specification archived out of the repository root |

---

## Tech Stack (100% Free & Open-Source)

- **Interactive Web App:** Streamlit + Plotly (`app.py`, deployable free on Streamlit Community Cloud)
- **Python 3.12:** `pandas`, `numpy`, `scipy`, `sqlalchemy`, `psycopg2-binary`, `faker`, `python-dotenv`, `requests`, `matplotlib`, `pyarrow`, `pytest`, `streamlit`, `plotly`
- **Warehouse:** PostgreSQL 14+ (Neon or Supabase free tier, `sslmode=require`)
- **BI & Self-Service:** Power BI Desktop (DAX, Power Query M, What-If Parameters, Row-Level Security)
- **Automation & Alerting:** GitHub Actions + Slack Incoming Webhook (`--dry-run` local fallback)

---

## Quickstart Guide

### 1. Local Offline Setup (Zero Cloud Credentials Required)

```powershell
# Clone & create Python 3.12 virtual environment
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 1. Generate deterministic raw CSVs & audit embedded business signals
.\.venv\Scripts\python.exe src/generate_data.py

# 2. Run automated DQ gates & export cleaned Star Schema to data/processed/
.\.venv\Scripts\python.exe src/etl_pipeline.py --local-only

# 3. Run 30-day rolling 2-sigma anomaly detector in offline dry-run mode
.\.venv\Scripts\python.exe src/anomaly_detector.py --local --dry-run

# 4. Run SciPy A/B repricing statistical validation & regenerate 2-panel chart
.\.venv\Scripts\python.exe src/ab_pricing_analysis.py --local

# 5. Execute the 5-test unit suite
.\.venv\Scripts\python.exe -m pytest tests/test_etl.py -v
```

### 2. Live Cloud PostgreSQL (Neon / Supabase) & Slack Alerting

1. Copy `.env.example` to `.env` (never commit `.env`—it is gitignored):
   - `DATABASE_URL=postgresql://<user>:<password>@<ep-host.region.aws.neon.tech>/neondb?sslmode=require`
   - `SLACK_WEBHOOK_URL=https://hooks.slack.com/services/...`
2. Run live ETL (applies `sql/schema.sql`, idempotently upserts all 6 tables, and executes `sql/kpi_views.sql`):
   ```powershell
   .\.venv\Scripts\python.exe src/etl_pipeline.py
   ```
3. Run live anomaly check & Slack post:
   ```powershell
   .\.venv\Scripts\python.exe src/anomaly_detector.py
   ```

### 3. GitHub Actions Daily Automation

Add two Repository Secrets under **Settings → Secrets and variables → Actions**:
- `DATABASE_URL` — Neon/Supabase PostgreSQL connection string (`sslmode=require`)
- `SLACK_WEBHOOK_URL` — Slack Incoming Webhook HTTPS URL (optional; omits live post & falls back to `--dry-run` artifact when unset)

The workflow triggers automatically daily at **06:00 UTC** and supports manual `workflow_dispatch` runs (with optional `dry_run` toggle).

---

### 4. Interactive Streamlit Dashboard (`app.py`)

**Live App (Streamlit Community Cloud):** https://ecommerce-unit-economics-bi.streamlit.app *(connected to live Neon PostgreSQL via Streamlit Secrets; automatically falls back to `data/processed/` Parquet files offline).*

Launch locally:

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

Includes 4 executive tabs matching the Power BI specification:
1. **Executive P&L & Waterfall** — KPI cards, Contribution Margin waterfall bridge & 30-day rolling trend
2. **SKU Margin Leakage** — Volume vs. CM% scatter plot highlighting the 16 loss-making SKUs + filterable drill-down table
3. **What-If Simulator** — Live Price %, Return-Rate pp & COGS % sliders recalculating profit & delta vs. baseline
4. **Channels, Suppliers & RLS** — Fan-out-free Channel CAC vs. CM-LTV, Supplier SLA compliance & simulated Category Manager RLS role switcher (`All Categories` / `Hoodies` / `Graphic Tees` / `Tote Bags` / `Sweatshirts`)

---

## Power BI Executive Dashboard

Download the complete interactive workbook: [`powerbi/ecommerce_margin_command_center.pbix`](powerbi/ecommerce_margin_command_center.pbix) (DAX & RLS source library in [`powerbi/dax_measures.dax`](powerbi/dax_measures.dax)).

### Page 1 — Executive P&L & Margin Waterfall
![Power BI Page 1 — Executive P&L & Margin Waterfall](docs/assets/pbi_page1_pnl.png)
*Headline P&L KPIs, true contribution margin bridge (Gross → Discounts → Return Loss → Unrecovered POD COGS → Fulfillment → Fees → CM), and 30-day rolling margin trend.*

### Page 2 — SKU Margin Leakage Quadrant
![Power BI Page 2 — SKU Margin Leakage](docs/assets/pbi_page2_leakage.png)
*Sales volume vs. contribution margin % scatter plot colored by `[Margin Status Color]` exposing the 16 loss-making SKUs alongside the SKU drill-down table.*

### Page 3 — Channels & Supplier SLA Compliance
![Power BI Page 3 — Channels and Supplier SLA](docs/assets/pbi_page3_channels_sla.png)
*Channel CAC vs. CM-based LTV, payback efficiency, and supplier SLA breach rate & shipping subsidy breakdown.*

### Page 4 — What-If Simulator & Category Manager RLS
![Power BI Page 4 — What-If Simulator and RLS](docs/assets/pbi_page4_whatif_rls.png)
*Live Price %, Return-Rate pp, and COGS % What-If parameter stress-testing with Category Manager Row-Level Security (`dim_sku[category]`) verification.*

---

## License & Data Note

All transactional records are **100% synthetic** (`seed=42`) generated specifically for analytics portfolio demonstration. Zero proprietary company data is included.
