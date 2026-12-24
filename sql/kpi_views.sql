-- =============================================================================
-- E-Commerce Unit Economics & Profitability Command Center
-- Production Analytical SQL Views (PostgreSQL 14+ / Neon / Supabase)
-- Enforces Single-Source-of-Truth formulas from docs/PROJECT_SPEC.md (Sec. 5)
-- Executed automatically by src/etl_pipeline.py in live PostgreSQL mode.
-- =============================================================================

-- Use DROP VIEW IF EXISTS + CREATE VIEW so column changes never break reruns.
DROP VIEW IF EXISTS vw_sku_unit_economics;
DROP VIEW IF EXISTS vw_daily_margin_waterfall;
DROP VIEW IF EXISTS vw_channel_cac_ltv;
DROP VIEW IF EXISTS vw_supplier_sla_compliance;

-- -----------------------------------------------------------------------------
-- 1. vw_sku_unit_economics
-- Grain: 1 row per sku_id (LEFT JOIN preserves SKUs with zero orders)
-- Ratio-of-sums enforced: SUM(contribution_margin) / NULLIF(SUM(net_revenue), 0)
-- -----------------------------------------------------------------------------
CREATE VIEW vw_sku_unit_economics AS
WITH sku_agg AS (
    SELECT
        s.sku_id,
        s.sku_name,
        s.category,
        s.supplier_id,
        COUNT(DISTINCT f.order_id)                                                  AS orders,
        COUNT(f.order_line_id)                                                      AS order_lines,
        COALESCE(SUM(f.quantity), 0)                                                AS units_sold,
        COALESCE(SUM(CASE WHEN f.is_returned THEN f.quantity ELSE 0 END), 0)        AS returned_units,
        COALESCE(SUM(f.gross_revenue), 0)::NUMERIC(14, 2)                           AS gross_revenue,
        COALESCE(SUM(f.discount_amount), 0)::NUMERIC(14, 2)                         AS total_discounts,
        COALESCE(SUM(f.net_revenue), 0)::NUMERIC(14, 2)                             AS net_revenue,
        COALESCE(SUM(f.total_cogs), 0)::NUMERIC(14, 2)                              AS total_cogs,
        COALESCE(SUM(f.net_fulfillment_cost), 0)::NUMERIC(14, 2)                    AS net_fulfillment_cost,
        COALESCE(SUM(f.platform_fee), 0)::NUMERIC(14, 2)                            AS platform_fee,
        COALESCE(SUM(f.contribution_margin), 0)::NUMERIC(14, 2)                     AS contribution_margin
    FROM dim_sku AS s
    LEFT JOIN fact_orders AS f
        ON s.sku_id = f.sku_id
    GROUP BY s.sku_id, s.sku_name, s.category, s.supplier_id
),
sku_ratios AS (
    SELECT
        *,
        ROUND(
            100.0 * returned_units::NUMERIC / NULLIF(units_sold, 0),
            2
        ) AS return_rate_pct,
        ROUND(
            contribution_margin / NULLIF(net_revenue, 0),
            6
        ) AS contribution_margin_pct
    FROM sku_agg
)
SELECT
    sku_id,
    sku_name,
    category,
    supplier_id,
    orders,
    order_lines,
    units_sold,
    returned_units,
    return_rate_pct,
    gross_revenue,
    total_discounts,
    net_revenue,
    total_cogs,
    net_fulfillment_cost,
    platform_fee,
    contribution_margin,
    contribution_margin_pct,
    CASE
        WHEN contribution_margin_pct IS NULL AND contribution_margin < 0 THEN 'Loss-Making'
        WHEN contribution_margin_pct IS NULL THEN 'Low Margin (<15%)'
        WHEN contribution_margin_pct < 0 THEN 'Loss-Making'
        WHEN contribution_margin_pct < 0.15 THEN 'Low Margin (<15%)'
        ELSE 'Healthy'
    END AS margin_status,
    DENSE_RANK() OVER (ORDER BY net_revenue DESC)   AS revenue_rank,
    DENSE_RANK() OVER (ORDER BY gross_revenue DESC) AS gross_revenue_rank
FROM sku_ratios
ORDER BY revenue_rank, sku_id;

-- -----------------------------------------------------------------------------
-- 2. vw_daily_margin_waterfall
-- Grain: 1 row per calendar day (spine-joined to dim_date so 30-day windows
-- represent exact calendar days even if a day has zero orders)
-- Bridge identity: gross_revenue - discounts - return_loss = net_revenue
-- -----------------------------------------------------------------------------
CREATE VIEW vw_daily_margin_waterfall AS
WITH daily_orders AS (
    SELECT
        order_date,
        SUM(gross_revenue)::NUMERIC(14, 2)                                               AS gross_revenue,
        SUM(discount_amount)::NUMERIC(14, 2)                                             AS discounts,
        SUM(CASE WHEN is_returned THEN order_revenue_after_discount ELSE 0 END)::NUMERIC(14, 2)
                                                                                         AS return_loss,
        SUM(net_revenue)::NUMERIC(14, 2)                                                 AS net_revenue,
        SUM(total_cogs)::NUMERIC(14, 2)                                                  AS total_cogs,
        SUM(net_fulfillment_cost)::NUMERIC(14, 2)                                        AS net_fulfillment_cost,
        SUM(platform_fee)::NUMERIC(14, 2)                                                AS platform_fee,
        SUM(contribution_margin)::NUMERIC(14, 2)                                         AS contribution_margin
    FROM fact_orders
    GROUP BY order_date
),
daily_spine AS (
    SELECT
        d.full_date,
        d.year,
        d.quarter,
        d.month,
        COALESCE(o.gross_revenue, 0)::NUMERIC(14, 2)        AS gross_revenue,
        COALESCE(o.discounts, 0)::NUMERIC(14, 2)            AS discounts,
        COALESCE(o.return_loss, 0)::NUMERIC(14, 2)          AS return_loss,
        COALESCE(o.net_revenue, 0)::NUMERIC(14, 2)          AS net_revenue,
        COALESCE(o.total_cogs, 0)::NUMERIC(14, 2)           AS total_cogs,
        COALESCE(o.net_fulfillment_cost, 0)::NUMERIC(14, 2) AS net_fulfillment_cost,
        COALESCE(o.platform_fee, 0)::NUMERIC(14, 2)         AS platform_fee,
        COALESCE(o.contribution_margin, 0)::NUMERIC(14, 2)  AS contribution_margin
    FROM dim_date AS d
    LEFT JOIN daily_orders AS o
        ON d.full_date = o.order_date
)
SELECT
    full_date,
    year,
    quarter,
    month,
    gross_revenue,
    discounts,
    return_loss,
    net_revenue,
    total_cogs,
    net_fulfillment_cost,
    platform_fee,
    contribution_margin,
    ROUND(contribution_margin / NULLIF(net_revenue, 0), 6) AS contribution_margin_pct,
    ROUND(
        AVG(contribution_margin) OVER (
            ORDER BY full_date
            ROWS BETWEEN 29 PRECEDING AND CURRENT ROW
        ),
        2
    ) AS rolling_30d_avg_contribution_margin,
    ROUND(
        SUM(contribution_margin) OVER (
            ORDER BY full_date
            ROWS BETWEEN 29 PRECEDING AND CURRENT ROW
        ) / NULLIF(
            SUM(net_revenue) OVER (
                ORDER BY full_date
                ROWS BETWEEN 29 PRECEDING AND CURRENT ROW
            ),
            0
        ),
        6
    ) AS rolling_30d_margin_pct
FROM daily_spine
ORDER BY full_date;

-- -----------------------------------------------------------------------------
-- 3. vw_channel_cac_ltv
-- Grain: 1 row per acquisition_channel
-- Isolated CTEs prevent Cartesian fan-out between fact_ad_spend & fact_orders.
-- LTV uses cumulative Contribution Margin (gold-standard unit economics).
-- -----------------------------------------------------------------------------
CREATE VIEW vw_channel_cac_ltv AS
WITH ad_spend_cte AS (
    SELECT
        acquisition_channel,
        SUM(ad_spend)::NUMERIC(14, 2) AS total_ad_spend,
        SUM(impressions)              AS total_impressions,
        SUM(clicks)                   AS total_clicks
    FROM fact_ad_spend
    GROUP BY acquisition_channel
),
customers_cte AS (
    SELECT
        c.acquisition_channel,
        COUNT(DISTINCT c.customer_id) AS new_customers,
        AVG(
            GREATEST(
                1.0,
                (max_dt.max_order_date - c.signup_date)::NUMERIC / 30.4375
            )
        ) AS avg_tenure_months
    FROM dim_customer AS c
    CROSS JOIN (
        SELECT COALESCE(MAX(order_date), DATE '2025-12-31') AS max_order_date
        FROM fact_orders
    ) AS max_dt
    GROUP BY c.acquisition_channel
),
orders_cte AS (
    SELECT
        c.acquisition_channel,
        COUNT(DISTINCT f.order_id)                          AS total_orders,
        COALESCE(SUM(f.net_revenue), 0)::NUMERIC(14, 2)     AS total_net_revenue,
        COALESCE(SUM(f.contribution_margin), 0)::NUMERIC(14, 2) AS total_contribution_margin
    FROM dim_customer AS c
    LEFT JOIN fact_orders AS f
        ON c.customer_id = f.customer_id
    GROUP BY c.acquisition_channel
),
channel_base AS (
    SELECT
        cu.acquisition_channel,
        COALESCE(a.total_ad_spend, 0)::NUMERIC(14, 2) AS total_ad_spend,
        cu.new_customers,
        ROUND(o.total_orders::NUMERIC / NULLIF(cu.new_customers, 0), 3)             AS avg_orders_per_customer,
        ROUND(COALESCE(a.total_ad_spend, 0)::NUMERIC / NULLIF(cu.new_customers, 0), 2)
                                                                                     AS cac,
        ROUND(o.total_contribution_margin / NULLIF(cu.new_customers, 0), 2)          AS avg_customer_ltv,
        ROUND(o.total_net_revenue / NULLIF(cu.new_customers, 0), 2)                  AS avg_customer_revenue_ltv,
        ROUND(
            (o.total_contribution_margin / NULLIF(cu.new_customers, 0))
            / NULLIF(cu.avg_tenure_months, 0),
            2
        )                                                                            AS avg_monthly_cm_per_customer
    FROM customers_cte AS cu
    LEFT JOIN ad_spend_cte AS a
        ON cu.acquisition_channel = a.acquisition_channel
    LEFT JOIN orders_cte AS o
        ON cu.acquisition_channel = o.acquisition_channel
)
SELECT
    acquisition_channel,
    total_ad_spend,
    new_customers,
    avg_orders_per_customer,
    cac,
    avg_customer_ltv,
    avg_customer_revenue_ltv,
    ROUND(avg_customer_ltv / NULLIF(cac, 0), 2) AS ltv_to_cac_ratio,
    avg_monthly_cm_per_customer,
    CASE
        WHEN avg_monthly_cm_per_customer > 0
            THEN ROUND(cac / avg_monthly_cm_per_customer, 2)
        ELSE NULL
    END AS cac_payback_months
FROM channel_base
ORDER BY ltv_to_cac_ratio DESC NULLS LAST;

-- -----------------------------------------------------------------------------
-- 4. vw_supplier_sla_compliance
-- Grain: 1 row per supplier_id
-- Tracks distinct shipments, SLA breach rates, and net shipping subsidies.
-- -----------------------------------------------------------------------------
CREATE VIEW vw_supplier_sla_compliance AS
WITH supplier_orders AS (
    SELECT
        s.supplier_id,
        s.supplier_name,
        s.region,
        s.sla_target_days,
        s.shipping_surcharge_base,
        COUNT(DISTINCT f.order_id)                                                  AS total_shipments,
        COUNT(f.order_line_id)                                                      AS total_order_lines,
        AVG(f.actual_fulfillment_days)::NUMERIC(10, 2)                              AS avg_fulfillment_days,
        SUM(CASE WHEN f.actual_fulfillment_days > s.sla_target_days THEN 1 ELSE 0 END)
                                                                                    AS sla_breach_count,
        AVG(f.actual_shipping_cost)::NUMERIC(10, 2)                                 AS avg_actual_shipping_cost,
        AVG(f.actual_shipping_cost - f.shipping_charged)::NUMERIC(10, 2)            AS avg_shipping_surcharge
    FROM dim_supplier AS s
    LEFT JOIN fact_orders AS f
        ON s.supplier_id = f.supplier_id
    GROUP BY
        s.supplier_id,
        s.supplier_name,
        s.region,
        s.sla_target_days,
        s.shipping_surcharge_base
)
SELECT
    supplier_id,
    supplier_name,
    region,
    total_shipments,
    total_order_lines,
    ROUND(COALESCE(avg_fulfillment_days, 0), 2) AS avg_fulfillment_days,
    sla_target_days,
    sla_breach_count,
    ROUND(
        100.0 * sla_breach_count::NUMERIC / NULLIF(total_order_lines, 0),
        2
    ) AS sla_breach_rate_pct,
    shipping_surcharge_base,
    ROUND(COALESCE(avg_actual_shipping_cost, 0), 2) AS avg_actual_shipping_cost,
    ROUND(COALESCE(avg_shipping_surcharge, 0), 2)   AS avg_shipping_surcharge
FROM supplier_orders
ORDER BY sla_breach_rate_pct DESC NULLS LAST;
