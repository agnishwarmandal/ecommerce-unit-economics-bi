"""Interactive Executive Companion App — E-Commerce Unit Economics Command Center.

Reads live from PostgreSQL (via DATABASE_URL in .env or st.secrets) with
automatic graceful fallback to local data/processed/*.parquet exports.

Run locally:
    streamlit run app.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.metrics import (  # noqa: E402
    STATUS_HEALTHY,
    STATUS_LOSS_MAKING,
    STATUS_LOW_MARGIN,
    VALID_CATEGORIES,
    classify_margin_status_series,
    normalize_database_url,
)

load_dotenv(REPO_ROOT / ".env")

COLOR_LOSS = "#DC2626"
COLOR_LOW = "#D97706"
COLOR_HEALTHY = "#16A34A"
COLOR_SLATE = "#334155"
COLOR_BLUE = "#0284C7"

st.set_page_config(
    page_title="POD Unit Economics Command Center",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle executive styling polish (explicit high-contrast colors on light surfaces)
st.markdown(
    """
    <style>
    .block-container { padding-top: 3.5rem !important; padding-bottom: 2rem; }
    html, body, .stApp {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
    }
    section[data-testid="stSidebar"] {
        background-color: #F8FAFC !important;
        border-right: 1px solid #CBD5E1;
    }
    section[data-testid="stSidebar"] * {
        color: #0F172A !important;
    }
    /* High-contrast KPI metric cards (prevents light-grey-on-white in any browser theme) */
    div[data-testid="stMetric"] {
        background-color: #F8FAFC !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 10px;
        padding: 0.7rem 0.85rem;
    }
    div[data-testid="stMetricLabel"],
    div[data-testid="stMetricLabel"] p,
    div[data-testid="stMetricLabel"] span,
    div[data-testid="stMetricLabel"] div {
        font-size: 0.78rem !important;
        font-weight: 700 !important;
        color: #1E293B !important;
        opacity: 1 !important;
        overflow: visible !important;
        text-overflow: unset !important;
    }
    div[data-testid="stMetricValue"],
    div[data-testid="stMetricValue"] div,
    div[data-testid="stMetricValue"] span {
        font-size: 1.32rem !important;
        font-weight: 700 !important;
        color: #0F172A !important;
        opacity: 1 !important;
    }
    div[data-testid="stMetricDelta"],
    div[data-testid="stMetricDelta"] div,
    div[data-testid="stMetricDelta"] span {
        font-weight: 600 !important;
        color: #334155;
        opacity: 1 !important;
    }
    /* Darken captions, muted hints, and tab labels for WCAG AA+ readability */
    div[data-testid="stCaptionContainer"],
    div[data-testid="stCaptionContainer"] p,
    div[data-testid="stCaptionContainer"] li,
    div[data-testid="stCaptionContainer"] span,
    div[data-testid="stCaptionContainer"] code {
        color: #334155 !important;
        opacity: 1 !important;
    }
    button[data-baseweb="tab"] {
        color: #334155 !important;
        font-weight: 600 !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #0F172A !important;
        font-weight: 700 !important;
    }
    /* Make inline inputs/selectboxes crisp dark text on white */
    div[data-baseweb="select"] > div,
    input[type="text"] {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
        border-color: #94A3B8 !important;
    }
    div[data-baseweb="select"] span,
    div[data-baseweb="select"] div {
        color: #0F172A !important;
    }
    .source-badge {
        padding: 0.45rem 0.75rem;
        border-radius: 8px;
        font-size: 0.82rem;
        font-weight: 700;
        margin-bottom: 0.75rem;
    }
    .badge-live { background: #DCFCE7; color: #14532D !important; border: 1px solid #86EFAC; }
    .badge-local { background: #FEF3C7; color: #78350F !important; border: 1px solid #FCD34D; }
    /* Ensure code block background, text & syntax-highlighted comments stay crisp */
    div[data-testid="stCode"] pre,
    pre {
        background-color: #F1F5F9 !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 8px !important;
    }
    pre code,
    pre code span,
    code,
    code span,
    .token.comment,
    .hljs-comment {
        color: #1E293B !important;
        opacity: 1 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _apply_high_contrast(fig: go.Figure) -> go.Figure:
    """Enforce crisp dark typography across all Plotly chart elements on white."""
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font={"color": "#0F172A", "size": 12},
        title_font={"color": "#0F172A", "size": 15},
        legend={"font": {"color": "#0F172A"}},
        xaxis={
            "title_font": {"color": "#1E293B"},
            "tickfont": {"color": "#1E293B"},
            "gridcolor": "#E2E8F0",
            "linecolor": "#94A3B8",
        },
        yaxis={
            "title_font": {"color": "#1E293B"},
            "tickfont": {"color": "#1E293B"},
            "gridcolor": "#E2E8F0",
            "linecolor": "#94A3B8",
        },
    )
    return fig


def _get_database_url() -> str | None:
    """Resolve DATABASE_URL from Streamlit secrets or environment variables."""
    try:
        if "DATABASE_URL" in st.secrets and str(st.secrets["DATABASE_URL"]).strip():
            return str(st.secrets["DATABASE_URL"]).strip()
    except Exception:
        pass
    env_url = os.getenv("DATABASE_URL", "").strip()
    return env_url or None


def _fmt_usd(val: float, decimals: int = 0) -> str:
    return f"-${abs(val):,.{decimals}f}" if val < 0 else f"${val:,.{decimals}f}"


@st.cache_data(ttl=300, show_spinner="Loading unit-economics warehouse...")
def load_warehouse_data() -> tuple[dict[str, pd.DataFrame], str, str]:
    """Load Star Schema tables from Neon PostgreSQL with Parquet fallback.

    Returns:
        Tuple of ``(tables_dict, source_mode, source_detail)``.
    """
    db_url = _get_database_url()
    tables_needed = [
        "dim_date",
        "dim_supplier",
        "dim_sku",
        "dim_customer",
        "fact_orders",
        "fact_ad_spend",
    ]
    if db_url:
        try:
            sa_url = normalize_database_url(db_url, require_ssl_remote=True)
            engine = create_engine(sa_url, connect_args={"connect_timeout": 10}, pool_pre_ping=True)
            loaded: dict[str, pd.DataFrame] = {}
            with engine.connect() as conn:
                for tbl in tables_needed:
                    loaded[tbl] = pd.read_sql(text(f"SELECT * FROM {tbl}"), conn)
            # Cast dates & numerics cleanly for Plotly/Pandas
            loaded["fact_orders"]["order_date"] = pd.to_datetime(loaded["fact_orders"]["order_date"])
            loaded["dim_customer"]["signup_date"] = pd.to_datetime(loaded["dim_customer"]["signup_date"])
            loaded["fact_ad_spend"]["spend_date"] = pd.to_datetime(loaded["fact_ad_spend"]["spend_date"])
            loaded["dim_date"]["full_date"] = pd.to_datetime(loaded["dim_date"]["full_date"])
            return loaded, "live", "Connected to live PostgreSQL (Neon SSL)"
        except Exception as exc:
            # Never leak credentials in UI warnings
            err_name = type(exc).__name__
            fallback_note = f"PostgreSQL unavailable ({err_name}); using local Parquet fallback"
    else:
        fallback_note = "No DATABASE_URL configured; using local Parquet fallback"

    processed_dir = REPO_ROOT / "data" / "processed"
    loaded_local: dict[str, pd.DataFrame] = {}
    for tbl in tables_needed:
        pq_path = processed_dir / f"{tbl}.parquet"
        if not pq_path.exists():
            raise FileNotFoundError(
                f"Missing offline dataset {pq_path}. Run `python src/etl_pipeline.py --local-only`."
            )
        loaded_local[tbl] = pd.read_parquet(pq_path)

    loaded_local["fact_orders"]["order_date"] = pd.to_datetime(loaded_local["fact_orders"]["order_date"])
    loaded_local["dim_customer"]["signup_date"] = pd.to_datetime(loaded_local["dim_customer"]["signup_date"])
    loaded_local["fact_ad_spend"]["spend_date"] = pd.to_datetime(loaded_local["fact_ad_spend"]["spend_date"])
    loaded_local["dim_date"]["full_date"] = pd.to_datetime(loaded_local["dim_date"]["full_date"])
    return loaded_local, "local", fallback_note


def _compute_sku_summary(orders: pd.DataFrame, skus: pd.DataFrame) -> pd.DataFrame:
    """Aggregate SKU unit economics using ratio-of-sums (matches vw_sku_unit_economics)."""
    orders = orders.copy()
    orders["returned_qty"] = np.where(orders["is_returned"].astype(bool), orders["quantity"], 0)
    agg = (
        orders.groupby("sku_id", as_index=False)
        .agg(
            orders=("order_id", "nunique"),
            order_lines=("order_line_id", "count"),
            units_sold=("quantity", "sum"),
            returned_units=("returned_qty", "sum"),
            gross_revenue=("gross_revenue", "sum"),
            total_discounts=("discount_amount", "sum"),
            order_revenue_after_discount=("order_revenue_after_discount", "sum"),
            net_revenue=("net_revenue", "sum"),
            total_cogs=("total_cogs", "sum"),
            net_fulfillment_cost=("net_fulfillment_cost", "sum"),
            platform_fee=("platform_fee", "sum"),
            return_shipping_cost=("return_shipping_cost", lambda s: s[orders.loc[s.index, "is_returned"].astype(bool)].sum()),
            contribution_margin=("contribution_margin", "sum"),
        )
    )
    out = skus[["sku_id", "sku_name", "category", "supplier_id", "list_price"]].merge(
        agg, on="sku_id", how="left"
    )
    num_cols = [
        "orders", "order_lines", "units_sold", "returned_units", "gross_revenue",
        "total_discounts", "order_revenue_after_discount", "net_revenue",
        "total_cogs", "net_fulfillment_cost", "platform_fee", "return_shipping_cost",
        "contribution_margin",
    ]
    out[num_cols] = out[num_cols].fillna(0.0)
    out["return_rate_pct"] = np.where(
        out["units_sold"] > 0, (out["returned_units"] / out["units_sold"]) * 100.0, 0.0
    )
    out["contribution_margin_pct"] = np.where(
        out["net_revenue"] > 0, out["contribution_margin"] / out["net_revenue"], np.nan
    )
    out["margin_status"] = classify_margin_status_series(
        out["contribution_margin_pct"], out["contribution_margin"]
    )
    return out.sort_values("contribution_margin", ascending=True).reset_index(drop=True)


def _compute_channel_cac_ltv(
    orders_all: pd.DataFrame,
    customers: pd.DataFrame,
    ad_spend: pd.DataFrame,
) -> pd.DataFrame:
    """Compute fan-out-free channel CAC, CM-LTV, LTV:CAC & payback months."""
    max_dt = orders_all["order_date"].max() if not orders_all.empty else pd.Timestamp("2025-12-31")
    spend_agg = ad_spend.groupby("acquisition_channel", as_index=False)["ad_spend"].sum().rename(
        columns={"ad_spend": "total_ad_spend"}
    )
    cust_t = customers.copy()
    cust_t["tenure_months"] = np.maximum(
        1.0, (max_dt - cust_t["signup_date"]).dt.days / 30.4375
    )
    cust_agg = cust_t.groupby("acquisition_channel", as_index=False).agg(
        new_customers=("customer_id", "nunique"),
        avg_tenure_months=("tenure_months", "mean"),
    )
    ord_merged = customers[["customer_id", "acquisition_channel"]].merge(
        orders_all[["customer_id", "order_id", "net_revenue", "contribution_margin"]],
        on="customer_id",
        how="left",
    )
    ord_agg = ord_merged.groupby("acquisition_channel", as_index=False).agg(
        total_orders=("order_id", "nunique"),
        total_net_revenue=("net_revenue", "sum"),
        total_cm=("contribution_margin", "sum"),
    )
    out = cust_agg.merge(spend_agg, on="acquisition_channel", how="left").merge(
        ord_agg, on="acquisition_channel", how="left"
    ).fillna(0.0)
    out["avg_orders_per_customer"] = out["total_orders"] / out["new_customers"].replace(0, np.nan)
    out["cac"] = out["total_ad_spend"] / out["new_customers"].replace(0, np.nan)
    out["avg_customer_ltv"] = out["total_cm"] / out["new_customers"].replace(0, np.nan)
    out["ltv_to_cac_ratio"] = out["avg_customer_ltv"] / out["cac"].replace(0, np.nan)
    out["avg_monthly_cm"] = out["avg_customer_ltv"] / out["avg_tenure_months"].replace(0, np.nan)
    out["cac_payback_months"] = np.where(
        out["avg_monthly_cm"] > 0, out["cac"] / out["avg_monthly_cm"], np.nan
    )
    return out.sort_values("ltv_to_cac_ratio", ascending=False).reset_index(drop=True)


def _compute_supplier_sla(orders: pd.DataFrame, suppliers: pd.DataFrame) -> pd.DataFrame:
    """Compute supplier SLA breach rate and average shipping subsidy."""
    m = orders.merge(suppliers[["supplier_id", "sla_target_days"]], on="supplier_id", how="left")
    m["is_breach"] = m["actual_fulfillment_days"] > m["sla_target_days"]
    m["shipping_subsidy"] = m["actual_shipping_cost"] - m["shipping_charged"]
    agg = m.groupby("supplier_id", as_index=False).agg(
        total_shipments=("order_id", "nunique"),
        total_order_lines=("order_line_id", "count"),
        avg_fulfillment_days=("actual_fulfillment_days", "mean"),
        sla_breach_count=("is_breach", "sum"),
        avg_actual_shipping_cost=("actual_shipping_cost", "mean"),
        avg_shipping_surcharge=("shipping_subsidy", "mean"),
    )
    out = suppliers.merge(agg, on="supplier_id", how="left").fillna(0.0)
    out["sla_breach_rate_pct"] = np.where(
        out["total_order_lines"] > 0,
        100.0 * out["sla_breach_count"] / out["total_order_lines"],
        0.0,
    )
    return out.sort_values("sla_breach_rate_pct", ascending=False).reset_index(drop=True)


def main() -> None:
    """Render the 4-tab E-Commerce Unit Economics Command Center."""
    data, source_mode, source_detail = load_warehouse_data()
    dim_sku = data["dim_sku"]
    dim_supplier = data["dim_supplier"]
    dim_customer = data["dim_customer"]
    fact_orders_all = data["fact_orders"]
    fact_ad_spend_all = data["fact_ad_spend"]

    # Join SKU category onto fact_orders for clean filtering & RLS
    orders_with_cat = fact_orders_all.merge(
        dim_sku[["sku_id", "sku_name", "category"]], on="sku_id", how="left"
    )

    # -----------------------------------------------------------------------
    # Sidebar: Data Source Badge, RLS Role Switcher & Date Filter
    # -----------------------------------------------------------------------
    with st.sidebar:
        st.title("Command Center")
        badge_cls = "badge-live" if source_mode == "live" else "badge-local"
        icon = "🟢" if source_mode == "live" else "🟡"
        st.markdown(
            f'<div class="source-badge {badge_cls}">{icon} {source_detail}</div>',
            unsafe_allow_html=True,
        )

        st.subheader("Row-Level Security (RLS)")
        role_options = ["All Categories (Executive)"] + list(VALID_CATEGORIES)
        selected_role = st.selectbox(
            "Simulated Manager Role",
            options=role_options,
            index=0,
            help="Mirrors Power BI USERPRINCIPALNAME() Category Manager RLS filters.",
        )

        st.subheader("Analysis Period")
        min_d = orders_with_cat["order_date"].min().date()
        max_d = orders_with_cat["order_date"].max().date()
        date_range = st.date_input(
            "Order Date Range",
            value=(min_d, max_d),
            min_value=min_d,
            max_value=max_d,
        )
        if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
            start_dt, end_dt = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
        else:
            start_dt, end_dt = pd.Timestamp(min_d), pd.Timestamp(max_d)

        st.divider()
        st.caption(
            "**Unit-Economics Rules (Single Source of Truth)**\n"
            "- Custom POD garment COGS is **unrecovered** on returns.\n"
            "- Payment fees apply to **pre-return** discounted revenue.\n"
            "- Margin % uses ratio-of-sums; `NULL` when net revenue = $0."
        )

    # Apply date + RLS filters
    date_mask = (orders_with_cat["order_date"] >= start_dt) & (orders_with_cat["order_date"] <= end_dt)
    orders_date_filtered = orders_with_cat.loc[date_mask].copy()
    ad_spend_filtered = fact_ad_spend_all.loc[
        (fact_ad_spend_all["spend_date"] >= start_dt) & (fact_ad_spend_all["spend_date"] <= end_dt)
    ].copy()

    if selected_role == "All Categories (Executive)":
        orders_df = orders_date_filtered
        skus_df = dim_sku
        rls_dax = "/* No filter — Executive sees all 4 categories */"
    else:
        orders_df = orders_date_filtered.loc[orders_date_filtered["category"] == selected_role].copy()
        skus_df = dim_sku.loc[dim_sku["category"] == selected_role].copy()
        rls_dax = f'dim_sku[category] = "{selected_role}"'

    # Header
    st.markdown("## E-Commerce Unit Economics & Profitability Command Center")
    st.caption(
        f"D2C Print-on-Demand Apparel | Active RLS Scope: **{selected_role}** "
        f"| Period: **{start_dt.strftime('%Y-%m-%d')}** to **{end_dt.strftime('%Y-%m-%d')}**"
    )

    if orders_df.empty:
        st.warning("No orders match the selected category and date filters.")
        return

    sku_summary = _compute_sku_summary(orders_df, skus_df)

    # Headline totals
    gross_rev = float(orders_df["gross_revenue"].sum())
    discounts = float(orders_df["discount_amount"].sum())
    is_ret = orders_df["is_returned"].astype(bool)
    return_loss = float(orders_df.loc[is_ret, "order_revenue_after_discount"].sum())
    net_rev = float(orders_df["net_revenue"].sum())
    total_cogs = float(orders_df["total_cogs"].sum())
    net_fulfill = float(orders_df["net_fulfillment_cost"].sum())
    platform_fee = float(orders_df["platform_fee"].sum())
    cm_total = float(orders_df["contribution_margin"].sum())
    cm_pct = (cm_total / net_rev) if net_rev > 0 else float("nan")
    units_total = float(orders_df["quantity"].sum())
    ret_units = float(orders_df.loc[is_ret, "quantity"].sum())
    ret_rate_pct = (ret_units / units_total * 100.0) if units_total > 0 else 0.0

    # -----------------------------------------------------------------------
    # 4 Executive Tabs
    # -----------------------------------------------------------------------
    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "📈 Executive P&L & Waterfall",
            "🔍 SKU Margin Leakage",
            "🎛️ What-If Simulator",
            "🌐 Channels, Suppliers & RLS",
        ]
    )

    # ===== TAB 1: EXECUTIVE P&L & WATERFALL =====
    with tab1:
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Gross Revenue", _fmt_usd(gross_rev))
        k2.metric("Net Revenue", _fmt_usd(net_rev), f"-${(discounts + return_loss) / 1000.0:,.1f}K vs Gross", delta_color="inverse")
        k3.metric("Contribution Margin", _fmt_usd(cm_total))
        k4.metric("Margin % (CM%)", f"{cm_pct:.2%}" if np.isfinite(cm_pct) else "N/A")
        k5.metric("Unit Return Rate", f"{ret_rate_pct:.1f}%", f"{int(ret_units):,} returns", delta_color="off")

        wf_fig = go.Figure(
            go.Waterfall(
                orientation="v",
                measure=["absolute", "relative", "relative", "total", "relative", "relative", "relative", "total"],
                x=[
                    "Gross Revenue",
                    "Discounts",
                    "Return Loss",
                    "Net Revenue",
                    "POD COGS (Unrecovered)",
                    "Net Fulfillment",
                    "Platform Fees",
                    "Contribution Margin",
                ],
                y=[gross_rev, -discounts, -return_loss, 0, -total_cogs, -net_fulfill, -platform_fee, 0],
                text=[
                    _fmt_usd(gross_rev),
                    _fmt_usd(-discounts),
                    _fmt_usd(-return_loss),
                    _fmt_usd(net_rev),
                    _fmt_usd(-total_cogs),
                    _fmt_usd(-net_fulfill),
                    _fmt_usd(-platform_fee),
                    _fmt_usd(cm_total),
                ],
                textposition="outside",
                increasing={"marker": {"color": COLOR_HEALTHY}},
                decreasing={"marker": {"color": COLOR_LOSS}},
                totals={"marker": {"color": COLOR_BLUE}},
                connector={"line": {"color": "#94A3B8", "width": 1.2}},
            )
        )
        wf_fig.update_layout(
            title="Contribution Margin P&L Waterfall (USD)",
            yaxis_title="USD",
            height=420,
            margin={"t": 55, "b": 40, "l": 50, "r": 25},
        )
        _apply_high_contrast(wf_fig)
        st.plotly_chart(wf_fig, use_container_width=True)

        # Daily CM + 30-day rolling trend
        daily = (
            orders_df.groupby("order_date", as_index=False)
            .agg(net_revenue=("net_revenue", "sum"), contribution_margin=("contribution_margin", "sum"))
            .sort_values("order_date")
        )
        full_days = pd.DataFrame({"order_date": pd.date_range(start_dt, end_dt, freq="D")})
        daily = full_days.merge(daily, on="order_date", how="left").fillna(0.0)
        daily["rolling_30d_cm"] = daily["contribution_margin"].rolling(30, min_periods=1).mean()

        tr_fig = go.Figure()
        tr_fig.add_trace(
            go.Bar(
                x=daily["order_date"],
                y=daily["contribution_margin"],
                name="Daily Contribution Margin ($)",
                marker_color="#BAE6FD",
                opacity=0.85,
            )
        )
        tr_fig.add_trace(
            go.Scatter(
                x=daily["order_date"],
                y=daily["rolling_30d_cm"],
                name="30-Day Rolling Avg CM ($)",
                line={"color": COLOR_SLATE, "width": 2.5},
            )
        )
        tr_fig.update_layout(
            title="Daily Contribution Margin & 30-Day Rolling Average (Q4 Peak Highlighted)",
            yaxis_title="Contribution Margin ($)",
            xaxis_title="Order Date",
            height=340,
            legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
            margin={"t": 60, "b": 40, "l": 50, "r": 25},
        )
        _apply_high_contrast(tr_fig)
        st.plotly_chart(tr_fig, use_container_width=True)

    # ===== TAB 2: SKU MARGIN LEAKAGE =====
    with tab2:
        loss_df = sku_summary[sku_summary["margin_status"] == STATUS_LOSS_MAKING]
        low_df = sku_summary[sku_summary["margin_status"] == STATUS_LOW_MARGIN]
        healthy_df = sku_summary[sku_summary["margin_status"] == STATUS_HEALTHY]

        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Loss-Making SKUs", f"{len(loss_df)} / {len(sku_summary)}", f"{len(loss_df) / max(1, len(sku_summary)):.1%} of catalog", delta_color="inverse")
        s2.metric("Low Margin (<15%)", f"{len(low_df)}")
        s3.metric("Healthy SKUs (≥15%)", f"{len(healthy_df)}")
        s4.metric("Total Negative CM Bleed", _fmt_usd(float(loss_df["contribution_margin"].sum())))

        plot_df = sku_summary.copy()
        plot_df["cm_pct_plot"] = (plot_df["contribution_margin_pct"] * 100.0).fillna(-100.0)
        sc_fig = px.scatter(
            plot_df,
            x="units_sold",
            y="cm_pct_plot",
            size="gross_revenue",
            color="margin_status",
            color_discrete_map={
                STATUS_LOSS_MAKING: COLOR_LOSS,
                STATUS_LOW_MARGIN: COLOR_LOW,
                STATUS_HEALTHY: COLOR_HEALTHY,
            },
            hover_name="sku_name",
            hover_data={
                "sku_id": True,
                "category": True,
                "units_sold": ":,.0f",
                "return_rate_pct": ":.1f",
                "gross_revenue": ":$,.2f",
                "contribution_margin": ":$,.2f",
                "cm_pct_plot": ":.1f",
            },
            labels={
                "units_sold": "Units Sold",
                "cm_pct_plot": "Contribution Margin %",
                "margin_status": "Margin Status",
            },
            title="SKU Profitability Quadrant: Sales Volume vs. Contribution Margin % (Bubble Size = Gross Revenue)",
            height=450,
            template="plotly_white",
        )
        sc_fig.add_hline(y=0, line_dash="dash", line_color=COLOR_LOSS, annotation_text="Breakeven (0%)", annotation_position="bottom right", annotation_font_color="#991B1B")
        sc_fig.add_hline(y=15, line_dash="dot", line_color=COLOR_HEALTHY, annotation_text="Healthy Target (15%)", annotation_position="top right", annotation_font_color="#166534")
        sc_fig.update_layout(margin={"t": 55, "b": 40, "l": 50, "r": 25})
        _apply_high_contrast(sc_fig)
        st.plotly_chart(sc_fig, use_container_width=True)

        st.markdown("#### SKU Drill-Down Table")
        c_f1, c_f2 = st.columns([1, 2])
        status_filter = c_f1.multiselect(
            "Filter by Margin Status",
            options=[STATUS_LOSS_MAKING, STATUS_LOW_MARGIN, STATUS_HEALTHY],
            default=[STATUS_LOSS_MAKING, STATUS_LOW_MARGIN, STATUS_HEALTHY],
        )
        search_q = c_f2.text_input("Search SKU ID or Name", placeholder="e.g., SKU-003 or Hoodie")

        table_df = sku_summary[sku_summary["margin_status"].isin(status_filter)].copy()
        if search_q.strip():
            q = search_q.strip().lower()
            table_df = table_df[
                table_df["sku_id"].str.lower().str.contains(q)
                | table_df["sku_name"].str.lower().str.contains(q)
            ]

        display_cols = table_df[
            [
                "sku_id", "sku_name", "category", "units_sold", "return_rate_pct",
                "gross_revenue", "net_revenue", "total_cogs", "net_fulfillment_cost",
                "contribution_margin", "contribution_margin_pct", "margin_status",
            ]
        ].copy()
        display_cols["contribution_margin_pct"] = display_cols["contribution_margin_pct"] * 100.0
        st.dataframe(
            display_cols,
            use_container_width=True,
            hide_index=True,
            column_config={
                "sku_id": "SKU ID",
                "sku_name": "SKU Name",
                "category": "Category",
                "units_sold": st.column_config.NumberColumn("Units", format="%d"),
                "return_rate_pct": st.column_config.NumberColumn("Return %", format="%.1f%%"),
                "gross_revenue": st.column_config.NumberColumn("Gross Rev", format="$%.2f"),
                "net_revenue": st.column_config.NumberColumn("Net Rev", format="$%.2f"),
                "total_cogs": st.column_config.NumberColumn("COGS", format="$%.2f"),
                "net_fulfillment_cost": st.column_config.NumberColumn("Net Fulfill", format="$%.2f"),
                "contribution_margin": st.column_config.NumberColumn("CM ($)", format="$%.2f"),
                "contribution_margin_pct": st.column_config.NumberColumn("CM %", format="%.1f%%"),
                "margin_status": "Status",
            },
        )

    # ===== TAB 3: WHAT-IF SIMULATOR =====
    with tab3:
        st.markdown("Stress-test price, return-rate, and COGS levers live (mirrors `powerbi/dax_measures.dax` Section 4).")
        sl1, sl2, sl3, sl4 = st.columns([1.2, 1.2, 1.2, 1.1])
        price_chg_pct = sl1.slider("Price Change %", min_value=-20, max_value=30, value=12, step=1) / 100.0
        ret_delta_pp = sl2.slider("Return Rate Delta (pp)", min_value=-10, max_value=10, value=0, step=1) / 100.0
        cogs_chg_pct = sl3.slider("COGS Change %", min_value=-15, max_value=20, value=0, step=1) / 100.0
        sim_scope = sl4.radio("Simulation Scope", ["Loss-Making SKUs Only", "All Filtered SKUs"], index=0)

        sim_base = sku_summary.copy()
        if sim_scope == "Loss-Making SKUs Only":
            sim_base = sim_base[sim_base["margin_status"] == STATUS_LOSS_MAKING].copy()

        if sim_base.empty:
            st.info("No loss-making SKUs exist in the active RLS scope.")
        else:
            base_rev_after_disc = sim_base["order_revenue_after_discount"]
            base_ret_rate = np.where(sim_base["units_sold"] > 0, sim_base["returned_units"] / sim_base["units_sold"], 0.0)
            sim_ret_rate = np.clip(base_ret_rate + ret_delta_pp, 0.0, 1.0)
            hist_avg_ret_ship = np.where(
                sim_base["returned_units"] > 0,
                sim_base["return_shipping_cost"] / sim_base["returned_units"],
                7.50,
            )
            forward_fulfill = sim_base["net_fulfillment_cost"] - sim_base["return_shipping_cost"]

            sim_base["sim_net_revenue"] = base_rev_after_disc * (1.0 + price_chg_pct) * (1.0 - sim_ret_rate)
            sim_base["sim_cogs"] = sim_base["total_cogs"] * (1.0 + cogs_chg_pct)
            sim_base["sim_platform_fee"] = sim_base["platform_fee"] * (1.0 + price_chg_pct)
            sim_base["sim_ret_ship"] = sim_base["units_sold"] * sim_ret_rate * hist_avg_ret_ship
            sim_base["sim_cm"] = (
                sim_base["sim_net_revenue"]
                - sim_base["sim_cogs"]
                - forward_fulfill
                - sim_base["sim_ret_ship"]
                - sim_base["sim_platform_fee"]
            )

            b_cm = float(sim_base["contribution_margin"].sum())
            s_cm = float(sim_base["sim_cm"].sum())
            s_net = float(sim_base["sim_net_revenue"].sum())
            s_cm_pct = (s_cm / s_net) if s_net > 0 else float("nan")
            delta_cm = s_cm - b_cm

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Baseline CM", _fmt_usd(b_cm))
            m2.metric("Simulated Net Revenue", _fmt_usd(s_net))
            m3.metric("Simulated CM", _fmt_usd(s_cm), _fmt_usd(delta_cm))
            m4.metric("Simulated CM %", f"{s_cm_pct:.2%}" if np.isfinite(s_cm_pct) else "N/A")

            cat_cmp = sim_base.groupby("category", as_index=False).agg(
                Baseline=("contribution_margin", "sum"),
                Simulated=("sim_cm", "sum"),
            )
            cat_melt = cat_cmp.melt(id_vars="category", var_name="Scenario", value_name="Contribution Margin ($)")
            sim_fig = px.bar(
                cat_melt,
                x="category",
                y="Contribution Margin ($)",
                color="Scenario",
                barmode="group",
                color_discrete_map={"Baseline": "#475569", "Simulated": COLOR_BLUE},
                title=f"Baseline vs. Simulated Contribution Margin by Category ({sim_scope})",
                template="plotly_white",
                height=390,
            )
            sim_fig.add_hline(y=0, line_color="#0F172A", line_width=1.0)
            sim_fig.update_layout(margin={"t": 55, "b": 40, "l": 50, "r": 25})
            _apply_high_contrast(sim_fig)
            st.plotly_chart(sim_fig, use_container_width=True)

            st.info(
                "**Experiment Cross-Check:** Our SciPy A/B repricing test (`src/ab_pricing_analysis.py`) "
                "evaluated `+12%` price with `-4%` CVR elasticity on all 16 loss-making SKUs across 80,000 sessions "
                "and issued a **SHIP** recommendation (Welch `p = 2.20e-05`, 10k bootstrap 95% CI `[$0.070, $0.190]`/visitor)."
            )

    # ===== TAB 4: CHANNELS, SUPPLIERS & RLS =====
    with tab4:
        col_l, col_r = st.columns(2)

        with col_l:
            st.markdown("#### Channel CAC vs. CM-Based LTV")
            ch_df = _compute_channel_cac_ltv(orders_date_filtered, dim_customer, ad_spend_filtered)
            ch_melt = ch_df.melt(
                id_vars="acquisition_channel",
                value_vars=["cac", "avg_customer_ltv"],
                var_name="Metric",
                value_name="USD",
            )
            ch_melt["Metric"] = ch_melt["Metric"].map({"cac": "CAC ($)", "avg_customer_ltv": "CM-LTV ($)"})
            ch_fig = px.bar(
                ch_melt,
                x="acquisition_channel",
                y="USD",
                color="Metric",
                barmode="group",
                color_discrete_map={"CAC ($)": COLOR_LOSS, "CM-LTV ($)": COLOR_HEALTHY},
                template="plotly_white",
                height=350,
            )
            ch_fig.update_layout(xaxis_title="Acquisition Channel", yaxis_title="USD / Customer", margin={"t": 20, "b": 30})
            _apply_high_contrast(ch_fig)
            st.plotly_chart(ch_fig, use_container_width=True)

            st.dataframe(
                ch_df[["acquisition_channel", "total_ad_spend", "new_customers", "cac", "avg_customer_ltv", "ltv_to_cac_ratio", "cac_payback_months"]],
                use_container_width=True,
                hide_index=True,
                column_config={
                    "acquisition_channel": "Channel",
                    "total_ad_spend": st.column_config.NumberColumn("Ad Spend", format="$%.0f"),
                    "new_customers": st.column_config.NumberColumn("Customers", format="%d"),
                    "cac": st.column_config.NumberColumn("CAC", format="$%.2f"),
                    "avg_customer_ltv": st.column_config.NumberColumn("CM-LTV", format="$%.2f"),
                    "ltv_to_cac_ratio": st.column_config.NumberColumn("LTV:CAC", format="%.2fx"),
                    "cac_payback_months": st.column_config.NumberColumn("Payback (mo)", format="%.2f"),
                },
            )

        with col_r:
            st.markdown("#### Supplier SLA Compliance & Shipping Subsidy")
            sup_df = _compute_supplier_sla(orders_df, dim_supplier)
            sup_fig = px.bar(
                sup_df,
                x="sla_breach_rate_pct",
                y="supplier_name",
                orientation="h",
                color="sla_breach_rate_pct",
                color_continuous_scale=["#16A34A", "#D97706", "#DC2626"],
                labels={"sla_breach_rate_pct": "SLA Breach Rate %", "supplier_name": "Supplier"},
                template="plotly_white",
                height=350,
            )
            sup_fig.update_layout(coloraxis_showscale=False, yaxis={"categoryorder": "total ascending"}, margin={"t": 20, "b": 30})
            _apply_high_contrast(sup_fig)
            st.plotly_chart(sup_fig, use_container_width=True)

            st.dataframe(
                sup_df[["supplier_name", "region", "total_shipments", "avg_fulfillment_days", "sla_target_days", "sla_breach_rate_pct", "avg_shipping_surcharge"]],
                use_container_width=True,
                hide_index=True,
                column_config={
                    "supplier_name": "Supplier",
                    "region": "Region",
                    "total_shipments": st.column_config.NumberColumn("Shipments", format="%d"),
                    "avg_fulfillment_days": st.column_config.NumberColumn("Avg Days", format="%.2f"),
                    "sla_target_days": st.column_config.NumberColumn("SLA Target", format="%d"),
                    "sla_breach_rate_pct": st.column_config.NumberColumn("Breach %", format="%.2f%%"),
                    "avg_shipping_surcharge": st.column_config.NumberColumn("Avg Subsidy", format="$%.2f"),
                },
            )

        st.divider()
        total_company_cm = float(orders_date_filtered["contribution_margin"].sum())
        cm_share = (cm_total / total_company_cm * 100.0) if total_company_cm != 0 else 0.0
        st.markdown("#### Simulated Category Manager RLS Audit")
        r1, r2, r3 = st.columns(3)
        r1.metric("Active RLS Role", selected_role)
        r2.metric("Visible SKUs", f"{len(skus_df)} / {len(dim_sku)}")
        r3.metric("Share of Company CM", f"{cm_share:.1f}%")
        st.code(f"// Equivalent Power BI DAX RLS Filter (powerbi/dax_measures.dax)\n{rls_dax}", language="dax")


if __name__ == "__main__":
    main()
