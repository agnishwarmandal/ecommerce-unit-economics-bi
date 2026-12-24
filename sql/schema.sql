-- =============================================================================
-- E-Commerce Unit Economics & Profitability Command Center
-- PostgreSQL Star Schema DDL (Neon / Supabase / PostgreSQL 14+ compatible)
-- Idempotent: safe to execute repeatedly without dropping existing data/views
-- =============================================================================

-- -----------------------------------------------------------------------------
-- 1. Dimension: Calendar Date Spine
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS dim_date (
    date_key      INTEGER PRIMARY KEY,           -- YYYYMMDD surrogate integer key
    full_date     DATE NOT NULL UNIQUE,          -- Natural date key referenced by facts
    year          SMALLINT NOT NULL,
    quarter       SMALLINT NOT NULL CHECK (quarter BETWEEN 1 AND 4),
    month         SMALLINT NOT NULL CHECK (month BETWEEN 1 AND 12),
    month_name    VARCHAR(12) NOT NULL,
    week_of_year  SMALLINT NOT NULL CHECK (week_of_year BETWEEN 1 AND 53),
    is_weekend    BOOLEAN NOT NULL
);

-- -----------------------------------------------------------------------------
-- 2. Dimension: POD Fulfillment Suppliers
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS dim_supplier (
    supplier_id              VARCHAR(16) PRIMARY KEY,
    supplier_name            VARCHAR(100) NOT NULL,
    region                   VARCHAR(50) NOT NULL,
    sla_target_days          INTEGER NOT NULL CHECK (sla_target_days > 0),
    shipping_surcharge_base  NUMERIC(10, 2) NOT NULL CHECK (shipping_surcharge_base >= 0)
);

-- -----------------------------------------------------------------------------
-- 3. Dimension: SKUs (Products)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS dim_sku (
    sku_id          VARCHAR(16) PRIMARY KEY,
    sku_name        VARCHAR(120) NOT NULL,
    category        VARCHAR(40) NOT NULL,
    list_price      NUMERIC(10, 2) NOT NULL CHECK (list_price > 0),
    base_cogs       NUMERIC(10, 2) NOT NULL CHECK (base_cogs >= 0),
    print_cost      NUMERIC(10, 2) NOT NULL CHECK (print_cost >= 0),
    packaging_cost  NUMERIC(10, 2) NOT NULL CHECK (packaging_cost >= 0),
    supplier_id     VARCHAR(16) NOT NULL REFERENCES dim_supplier (supplier_id)
);

-- -----------------------------------------------------------------------------
-- 4. Dimension: Customers
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS dim_customer (
    customer_id          VARCHAR(20) PRIMARY KEY,
    signup_date          DATE NOT NULL REFERENCES dim_date (full_date),
    acquisition_channel  VARCHAR(40) NOT NULL,
    country              VARCHAR(60) NOT NULL
);

-- -----------------------------------------------------------------------------
-- 5. Fact: Order Line Items (with Single-Source-of-Truth Unit Economics)
-- Grain: 1 row per order_line_id
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS fact_orders (
    order_line_id                 VARCHAR(24) PRIMARY KEY,
    order_id                      VARCHAR(24) NOT NULL,
    order_date                    DATE NOT NULL REFERENCES dim_date (full_date),
    customer_id                   VARCHAR(20) NOT NULL REFERENCES dim_customer (customer_id),
    sku_id                        VARCHAR(16) NOT NULL REFERENCES dim_sku (sku_id),
    supplier_id                   VARCHAR(16) NOT NULL REFERENCES dim_supplier (supplier_id),
    -- Operational columns
    quantity                      INTEGER NOT NULL CHECK (quantity > 0),
    discount_amount               NUMERIC(12, 2) NOT NULL CHECK (discount_amount >= 0),
    shipping_charged              NUMERIC(10, 2) NOT NULL CHECK (shipping_charged >= 0),
    actual_shipping_cost          NUMERIC(10, 2) NOT NULL CHECK (actual_shipping_cost >= 0),
    platform_fee_pct              NUMERIC(6, 4) NOT NULL CHECK (platform_fee_pct >= 0 AND platform_fee_pct <= 0.50),
    is_returned                   BOOLEAN NOT NULL,
    return_shipping_cost          NUMERIC(10, 2) NOT NULL CHECK (return_shipping_cost >= 0),
    actual_fulfillment_days       INTEGER NOT NULL CHECK (actual_fulfillment_days > 0),
    -- Snapshot SKU cost components & computed financial columns (Spec Section 5)
    list_price                    NUMERIC(10, 2) NOT NULL CHECK (list_price > 0),
    base_cogs                     NUMERIC(10, 2) NOT NULL CHECK (base_cogs >= 0),
    print_cost                    NUMERIC(10, 2) NOT NULL CHECK (print_cost >= 0),
    packaging_cost                NUMERIC(10, 2) NOT NULL CHECK (packaging_cost >= 0),
    gross_revenue                 NUMERIC(12, 2) NOT NULL,
    order_revenue_after_discount  NUMERIC(12, 2) NOT NULL,
    net_revenue                   NUMERIC(12, 2) NOT NULL,
    total_cogs                    NUMERIC(12, 2) NOT NULL,
    net_fulfillment_cost          NUMERIC(12, 2) NOT NULL,
    platform_fee                  NUMERIC(12, 2) NOT NULL,
    contribution_margin           NUMERIC(12, 2) NOT NULL,
    contribution_margin_pct       NUMERIC(10, 6),  -- NULL when net_revenue = 0
    margin_status                 VARCHAR(24) NOT NULL CHECK (
                                      margin_status IN ('Loss-Making', 'Low Margin (<15%)', 'Healthy')
                                  )
);

-- -----------------------------------------------------------------------------
-- 6. Fact: Daily Marketing Ad Spend
-- Grain: 1 row per (spend_date, acquisition_channel)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS fact_ad_spend (
    spend_id             VARCHAR(24) PRIMARY KEY,
    spend_date           DATE NOT NULL REFERENCES dim_date (full_date),
    acquisition_channel  VARCHAR(40) NOT NULL,
    ad_spend             NUMERIC(12, 2) NOT NULL CHECK (ad_spend >= 0),
    impressions          INTEGER NOT NULL CHECK (impressions >= 0),
    clicks               INTEGER NOT NULL CHECK (clicks >= 0),
    CONSTRAINT uq_fact_ad_spend_date_channel UNIQUE (spend_date, acquisition_channel),
    CONSTRAINT chk_fact_ad_spend_clicks_le_impr CHECK (clicks <= impressions)
);

-- -----------------------------------------------------------------------------
-- B-Tree Performance Indexes
-- -----------------------------------------------------------------------------
CREATE INDEX IF NOT EXISTS idx_fact_orders_order_date   ON fact_orders (order_date);
CREATE INDEX IF NOT EXISTS idx_fact_orders_sku_id       ON fact_orders (sku_id);
CREATE INDEX IF NOT EXISTS idx_fact_orders_customer_id  ON fact_orders (customer_id);
CREATE INDEX IF NOT EXISTS idx_fact_orders_supplier_id  ON fact_orders (supplier_id);
CREATE INDEX IF NOT EXISTS idx_fact_orders_order_id     ON fact_orders (order_id);
CREATE INDEX IF NOT EXISTS idx_fact_ad_spend_spend_date ON fact_ad_spend (spend_date);
