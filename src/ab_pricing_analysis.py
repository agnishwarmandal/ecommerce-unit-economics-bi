"""SciPy A/B repricing statistical validator & 2-panel visualization.

Simulates a 30-day randomized pricing experiment on loss-making SKUs identified
using the project's single-source-of-truth unit-economics formulas:
- Control: current ``list_price``
- Variant: ``+12%`` price uplift with ``-4%`` relative conversion elasticity

Runs:
1. Sample Ratio Mismatch (SRM) Chi-Square test (``p < 0.01`` flags SRM)
2. Two-proportion pooled z-test on conversion rate
3. Welch's t-test on contribution margin per visitor
4. Mann-Whitney U non-parametric test (zero-inflated/skewness robustness)
5. 10,000-iteration chunked bootstrap 95% CI on mean CM/visitor lift

Prints a ``SHIP / HOLD / ROLLBACK`` decision with projected annual profit impact
and writes a 2-panel chart to ``docs/assets/ab_pricing_results.png`` plus a
machine-readable summary JSON to ``docs/assets/ab_pricing_summary.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

# Ensure writable Matplotlib cache directory before importing pyplot
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mpl_cache_pod"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from scipy import stats
from sqlalchemy import create_engine, text

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.metrics import (
    RANDOM_SEED,
    get_repo_root,
    normalize_database_url,
)


# ---------------------------------------------------------------------------
# Data Loading & Loss-Making SKU Selection
# ---------------------------------------------------------------------------
def load_orders_data(local: bool = False, processed_dir: Path | None = None, database_url: str | None = None) -> pd.DataFrame:
    """Load enriched ``fact_orders`` from local Parquet/CSV or PostgreSQL."""
    if local:
        base_dir = processed_dir or (get_repo_root() / "data" / "processed")
        pq_path = base_dir / "fact_orders.parquet"
        csv_path = base_dir / "fact_orders.csv"
        if pq_path.exists():
            return pd.read_parquet(pq_path)
        if csv_path.exists():
            return pd.read_csv(csv_path)
        raise FileNotFoundError(
            f"Processed fact_orders not found in {base_dir}. Run `python src/etl_pipeline.py --local-only` first."
        )

    if not database_url:
        raise EnvironmentError(
            "DATABASE_URL is not set. Add it to .env or pass --local for offline execution."
        )
    engine = create_engine(normalize_database_url(database_url, require_ssl_remote=True), connect_args={"connect_timeout": 20})
    with engine.connect() as conn:
        return pd.read_sql(text("SELECT * FROM fact_orders"), conn)


def identify_loss_making_skus(orders_df: pd.DataFrame) -> pd.DataFrame:
    """Select SKUs with negative total contribution margin and summarize economics."""
    sku_agg = (
        orders_df.groupby("sku_id", as_index=False)
        .agg(
            order_lines=("order_line_id", "count"),
            units=("quantity", "sum"),
            returned_units=("quantity", lambda s: s[orders_df.loc[s.index, "is_returned"].astype(bool)].sum()),
            gross_revenue=("gross_revenue", "sum"),
            discount_amount=("discount_amount", "sum"),
            net_revenue=("net_revenue", "sum"),
            total_cogs=("total_cogs", "sum"),
            shipping_charged=("shipping_charged", "sum"),
            actual_shipping_cost=("actual_shipping_cost", "sum"),
            return_shipping_cost=("return_shipping_cost", lambda s: s[orders_df.loc[s.index, "is_returned"].astype(bool)].sum()),
            platform_fee=("platform_fee", "sum"),
            contribution_margin=("contribution_margin", "sum"),
        )
    )
    loss_skus = sku_agg[sku_agg["contribution_margin"] < 0].copy()
    if loss_skus.empty:
        raise ValueError("No loss-making SKUs found in orders_df to run repricing experiment.")

    loss_skus["avg_list_price"] = loss_skus["gross_revenue"] / loss_skus["units"]
    loss_skus["discount_rate"] = loss_skus["discount_amount"] / loss_skus["gross_revenue"]
    loss_skus["cogs_per_unit"] = loss_skus["total_cogs"] / loss_skus["units"]
    loss_skus["net_ship_per_line"] = (loss_skus["actual_shipping_cost"] - loss_skus["shipping_charged"]) / loss_skus["order_lines"]
    loss_skus["return_rate"] = loss_skus["returned_units"] / loss_skus["units"]
    loss_skus["avg_return_ship"] = np.where(
        loss_skus["returned_units"] > 0,
        loss_skus["return_shipping_cost"] / loss_skus["returned_units"],
        7.50,
    )
    loss_skus["avg_qty_per_line"] = loss_skus["units"] / loss_skus["order_lines"]
    loss_skus["platform_fee_pct"] = loss_skus["platform_fee"] / (loss_skus["gross_revenue"] - loss_skus["discount_amount"])
    return loss_skus.reset_index(drop=True)


# ---------------------------------------------------------------------------
# 30-Day Randomized Experiment Simulation
# ---------------------------------------------------------------------------
def simulate_ab_experiment(
    loss_skus_df: pd.DataFrame,
    n_visitors: int = 40000,
    price_uplift: float = 0.12,
    cvr_rel_change: float = -0.04,
    baseline_cvr: float = 0.035,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Simulate a 50/50 randomized 30-day pricing test on loss-making SKUs."""
    rng = np.random.default_rng(seed)

    # Randomized 50/50 assignment
    arm = np.where(rng.random(n_visitors) < 0.5, "variant", "control")
    is_variant = arm == "variant"

    # Weighted sampling across loss-making SKUs proportional to historical volume
    sku_probs = (loss_skus_df["order_lines"] / loss_skus_df["order_lines"].sum()).to_numpy()
    sku_idx = rng.choice(len(loss_skus_df), size=n_visitors, p=sku_probs)

    list_price = loss_skus_df["avg_list_price"].to_numpy()[sku_idx]
    discount_rate = loss_skus_df["discount_rate"].to_numpy()[sku_idx]
    cogs_per_unit = loss_skus_df["cogs_per_unit"].to_numpy()[sku_idx]
    net_ship = loss_skus_df["net_ship_per_line"].to_numpy()[sku_idx]
    ret_rate = loss_skus_df["return_rate"].to_numpy()[sku_idx]
    ret_ship = loss_skus_df["avg_return_ship"].to_numpy()[sku_idx]
    avg_qty = loss_skus_df["avg_qty_per_line"].to_numpy()[sku_idx]
    fee_pct = loss_skus_df["platform_fee_pct"].to_numpy()[sku_idx]

    # Conversion probability: -4% relative change under +12% price uplift
    cvr = np.where(is_variant, baseline_cvr * (1.0 + cvr_rel_change), baseline_cvr)
    converted = rng.random(n_visitors) < cvr

    # Order basket quantities (1-2+ units matching historical mean ~1.25)
    extra_qty_prob = np.clip(avg_qty - 1.0, 0.0, 0.9)
    qty = np.where(converted, 1 + (rng.random(n_visitors) < extra_qty_prob).astype(int), 0)

    # Exact Section 5 POD unit economics per visitor
    eff_price = np.where(is_variant, list_price * (1.0 + price_uplift), list_price)
    gross_rev = qty * eff_price
    disc = gross_rev * discount_rate
    rev_after_disc = gross_rev - disc
    is_returned = converted & (rng.random(n_visitors) < ret_rate)
    net_rev = np.where(is_returned, 0.0, rev_after_disc)
    total_cogs = qty * cogs_per_unit  # Unrecovered on POD returns!
    net_fulfill = np.where(converted, net_ship, 0.0) + np.where(is_returned, ret_ship, 0.0)
    platform_fee = rev_after_disc * fee_pct  # Charged on pre-return discounted revenue!
    cm_per_visitor = net_rev - total_cogs - net_fulfill - platform_fee

    return pd.DataFrame(
        {
            "visitor_id": np.arange(1, n_visitors + 1),
            "arm": arm,
            "sku_id": loss_skus_df["sku_id"].to_numpy()[sku_idx],
            "converted": converted.astype(int),
            "is_returned": is_returned.astype(int),
            "net_revenue": np.round(net_rev, 2),
            "contribution_margin": np.round(cm_per_visitor, 2),
        }
    )


# ---------------------------------------------------------------------------
# Statistical Tests (SRM, Two-Proportion z-test, Welch's t, Mann-Whitney, Boot)
# ---------------------------------------------------------------------------
def check_srm(
    n_control: int,
    n_variant: int,
    expected_ratio: float = 0.5,
    alpha: float = 0.01,
) -> dict[str, Any]:
    """Run Chi-Square Sample Ratio Mismatch check (flags imbalance if p < alpha)."""
    total = n_control + n_variant
    if total <= 0:
        raise ValueError("Total visitor count must be positive for SRM test.")
    expected = [total * (1.0 - expected_ratio), total * expected_ratio]
    chi2_stat, p_value = stats.chisquare(f_obs=[n_control, n_variant], f_exp=expected)
    return {
        "n_control": int(n_control),
        "n_variant": int(n_variant),
        "control_share": float(n_control / total),
        "variant_share": float(n_variant / total),
        "chi2_stat": float(chi2_stat),
        "p_value": float(p_value),
        "alpha": float(alpha),
        "srm_detected": bool(p_value < alpha),
    }


def two_proportion_z_test(conv_c: int, n_c: int, conv_v: int, n_v: int) -> dict[str, float]:
    """Exact two-sided pooled two-proportion z-test (zero statsmodels dependency)."""
    p_c = conv_c / n_c
    p_v = conv_v / n_v
    p_pool = (conv_c + conv_v) / (n_c + n_v)
    se = np.sqrt(max(1e-15, p_pool * (1.0 - p_pool) * (1.0 / n_c + 1.0 / n_v)))
    z_stat = (p_v - p_c) / se
    p_value = 2.0 * float(stats.norm.sf(abs(z_stat)))
    return {
        "cvr_control": float(p_c),
        "cvr_variant": float(p_v),
        "abs_diff": float(p_v - p_c),
        "rel_diff_pct": float(((p_v - p_c) / p_c) * 100.0) if p_c > 0 else 0.0,
        "z_stat": float(z_stat),
        "p_value": float(p_value),
    }


def _fmt_usd(val: float, decimals: int = 2) -> str:
    """Format USD amounts cleanly with minus sign before the dollar symbol."""
    return f"-${abs(val):,.{decimals}f}" if val < 0 else f"${val:,.{decimals}f}"


def bootstrap_mean_diff_ci(
    control_vals: np.ndarray,
    variant_vals: np.ndarray,
    n_boot: int = 10000,
    chunk_size: int = 500,
    seed: int = RANDOM_SEED,
) -> tuple[np.ndarray, float, float]:
    """Memory-safe, exact 10,000-iteration bootstrap for ``mean(variant) - mean(control)`` 95% CI.

    Uses an exact zero-inflated decomposition when >75% of values are exactly 0.0:
    resampling ``n`` values from a population of ``k`` non-zeros and ``n - k`` zeros
    is mathematically identical to drawing ``m ~ Binomial(n, k / n)`` non-zero values
    with replacement and dividing their sum by ``n``. Runs ~30x faster with identical CIs.
    """
    rng = np.random.default_rng(seed)

    def _boot_means(arr: np.ndarray) -> np.ndarray:
        n = len(arr)
        nz = arr[arr != 0.0]
        if len(nz) == 0:
            return np.zeros(n_boot, dtype=np.float64)
        # Exact fast path for zero-inflated session data (e.g., e-commerce conversion funnels)
        if len(nz) / n < 0.25:
            p_nz = len(nz) / n
            counts = rng.binomial(n, p_nz, size=n_boot)
            means = np.empty(n_boot, dtype=np.float64)
            n_nz = len(nz)
            # Vectorized prefix-sum lookup after sorting indices in chunks is unnecessary;
            # ~700-1400 draws x 10k is ~10M draws total (~0.2s in NumPy!)
            for i, m in enumerate(counts):
                if m > 0:
                    means[i] = nz[rng.integers(0, n_nz, size=int(m))].sum() / n
                else:
                    means[i] = 0.0
            return means
        # General dense chunked path
        out = np.empty(n_boot, dtype=np.float64)
        for start in range(0, n_boot, chunk_size):
            size = min(chunk_size, n_boot - start)
            idx = rng.integers(0, n, size=(size, n))
            out[start : start + size] = arr[idx].mean(axis=1)
        return out

    diffs = _boot_means(variant_vals) - _boot_means(control_vals)
    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    return diffs, float(ci_low), float(ci_high)


def make_decision(srm: dict[str, Any], welch_p: float, mw_p: float, ci_low: float, ci_high: float) -> tuple[str, str]:
    """Return strict (decision, rationale) according to pre-registered ship gates."""
    if srm["srm_detected"]:
        return "HOLD", "SRM detected (p < 0.01) — audit traffic randomization before reading results."
    if ci_low > 0 and welch_p < 0.05 and mw_p < 0.05:
        return "SHIP", "Positive contribution margin lift confirmed by Welch, Mann-Whitney U, and 95% bootstrap CI > $0."
    if ci_high < 0:
        return "ROLLBACK", "Statistically significant negative contribution margin impact (95% CI < $0)."
    return "HOLD", "Inconclusive margin lift — extend experiment duration to gather additional statistical power."


def run_statistical_tests(
    exp_df: pd.DataFrame,
    n_boot: int = 10000,
    seed: int = RANDOM_SEED,
    annualized_visitors_multiplier: float = 365.0 / 30.0,
) -> dict[str, Any]:
    """Execute full statistical validation suite and profit-impact projection."""
    control = exp_df[exp_df["arm"] == "control"]
    variant = exp_df[exp_df["arm"] == "variant"]

    c_cm = control["contribution_margin"].to_numpy(dtype=np.float64)
    v_cm = variant["contribution_margin"].to_numpy(dtype=np.float64)

    srm = check_srm(len(control), len(variant))
    cvr_test = two_proportion_z_test(
        int(control["converted"].sum()),
        len(control),
        int(variant["converted"].sum()),
        len(variant),
    )
    welch_stat, welch_p = stats.ttest_ind(v_cm, c_cm, equal_var=False)
    mw_stat, mw_p = stats.mannwhitneyu(v_cm, c_cm, alternative="two-sided")

    boot_diffs, ci_low, ci_high = bootstrap_mean_diff_ci(c_cm, v_cm, n_boot=n_boot, seed=seed)

    mean_c = float(c_cm.mean())
    mean_v = float(v_cm.mean())
    obs_diff = mean_v - mean_c

    # 95% CI for each arm mean (for Panel 1 error bars)
    se_c = float(c_cm.std(ddof=1) / np.sqrt(len(c_cm)))
    se_v = float(v_cm.std(ddof=1) / np.sqrt(len(v_cm)))

    decision, rationale = make_decision(srm, float(welch_p), float(mw_p), ci_low, ci_high)

    # Annualize based on total 30-day experiment traffic scaled to 365 days
    annual_visitors = len(exp_df) * annualized_visitors_multiplier
    return {
        "n_total": int(len(exp_df)),
        "srm": srm,
        "cvr_test": cvr_test,
        "cm_control_mean": mean_c,
        "cm_variant_mean": mean_v,
        "cm_control_ci95_half": 1.96 * se_c,
        "cm_variant_ci95_half": 1.96 * se_v,
        "cm_diff_mean": obs_diff,
        "cm_control_converted_avg": float(c_cm[control["converted"].to_numpy() == 1].mean()),
        "cm_variant_converted_avg": float(v_cm[variant["converted"].to_numpy() == 1].mean()),
        "welch_t_stat": float(welch_stat),
        "welch_p_value": float(welch_p),
        "mannwhitney_u_stat": float(mw_stat),
        "mannwhitney_p_value": float(mw_p),
        "bootstrap_iterations": int(n_boot),
        "bootstrap_ci_low": ci_low,
        "bootstrap_ci_high": ci_high,
        "bootstrap_diffs": boot_diffs,
        "decision": decision,
        "decision_rationale": rationale,
        "annualized_visitors": float(annual_visitors),
        "annual_profit_impact_est": float(obs_diff * annual_visitors),
        "annual_profit_impact_ci_low": float(ci_low * annual_visitors),
        "annual_profit_impact_ci_high": float(ci_high * annual_visitors),
    }


# ---------------------------------------------------------------------------
# 2-Panel Publication-Quality Visualization
# ---------------------------------------------------------------------------
def plot_ab_results(results: dict[str, Any], output_path: Path) -> None:
    """Save 2-panel A/B repricing chart (CM/visitor comparison + bootstrap CI)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "text.parse_math": False,  # Render literal '$' currency symbols without LaTeX mangling
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.6), dpi=180)
    fig.patch.set_facecolor("#FFFFFF")

    color_ctrl = "#64748B"  # slate
    color_var = "#0284C7"   # colorblind-safe sky blue
    decision_colors = {"SHIP": "#16A34A", "HOLD": "#D97706", "ROLLBACK": "#DC2626"}
    dec_color = decision_colors.get(results["decision"], "#334155")

    # ---- Panel 1: Mean Contribution Margin per Visitor (Control vs Variant)
    arms = ["Control\n(Current Price)", "Variant\n(+12% Price)"]
    means = [results["cm_control_mean"], results["cm_variant_mean"]]
    errs = [results["cm_control_ci95_half"], results["cm_variant_ci95_half"]]
    bars = ax1.bar(arms, means, yerr=errs, capsize=7, color=[color_ctrl, color_var], width=0.52, edgecolor="#0F172A", linewidth=0.6, error_kw={"ecolor": "#0F172A", "elinewidth": 1.3})
    ax1.axhline(0.0, color="#0F172A", linewidth=1.0, linestyle="-")
    ax1.set_title("Contribution Margin per Visitor (±95% CI)", fontsize=12, fontweight="bold", color="#0F172A", pad=12)
    ax1.set_ylabel("Mean Contribution Margin / Visitor (USD)", fontsize=10, color="#334155")
    ax1.grid(axis="y", color="#E2E8F0", linestyle="--", linewidth=0.7)
    ax1.set_axisbelow(True)

    # Expand y-limits generously so labels never collide with bars or annotations
    y_min = min(min(means) - max(errs), -0.05) * 1.45
    y_max = max(max(means) + max(errs), 0.12) * 1.55
    ax1.set_ylim(y_min, y_max)

    for bar, val, err in zip(bars, means, errs):
        va = "bottom" if val >= 0 else "top"
        y_pos = val + err + (y_max - y_min) * 0.025 if val >= 0 else val - err - (y_max - y_min) * 0.025
        label = f"${val:,.3f}" if val >= 0 else f"-${abs(val):,.3f}"
        ax1.text(bar.get_x() + bar.get_width() / 2, y_pos, label, ha="center", va=va, fontsize=10.5, fontweight="bold", color="#0F172A")

    cvr = results["cvr_test"]
    srm = results["srm"]
    srm_label = "PASS" if not srm["srm_detected"] else "FAIL (SRM)"
    info_text = (
        f"CVR Control: {cvr['cvr_control']:.2%} | Variant: {cvr['cvr_variant']:.2%} ({cvr['rel_diff_pct']:+.1f}%)\n"
        f"Conversion z-test p = {cvr['p_value']:.4f}\n"
        f"SRM Check: {srm_label} (p = {srm['p_value']:.4f})\n"
        f"Avg CM / Order: {_fmt_usd(results['cm_control_converted_avg'])} → {_fmt_usd(results['cm_variant_converted_avg'])}"
    )
    ax1.text(
        0.03,
        0.96,
        info_text,
        transform=ax1.transAxes,
        va="top",
        ha="left",
        fontsize=8.3,
        color="#1E293B",
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
    )

    # ---- Panel 2: 10,000-Iteration Bootstrap Distribution of Lift
    diffs = results["bootstrap_diffs"]
    ci_lo = results["bootstrap_ci_low"]
    ci_hi = results["bootstrap_ci_high"]
    obs = results["cm_diff_mean"]

    ax2.hist(diffs, bins=55, density=True, color="#93C5FD", edgecolor="#FFFFFF", linewidth=0.3, alpha=0.88, label="Bootstrap Samples (n=10,000)")
    ax2.axvspan(ci_lo, ci_hi, color="#0284C7", alpha=0.14, label=f"95% CI: [{_fmt_usd(ci_lo, 3)}, {_fmt_usd(ci_hi, 3)}]")
    ax2.axvline(0.0, color="#DC2626", linestyle="--", linewidth=1.6, label="Null Hypothesis ($0.000)")
    ax2.axvline(obs, color="#0F172A", linestyle="-", linewidth=1.8, label=f"Observed Lift: {_fmt_usd(obs, 3)}/visitor")

    ax2.set_title("Bootstrap Distribution of Margin Lift (Variant − Control)", fontsize=12, fontweight="bold", color="#0F172A", pad=12)
    ax2.set_xlabel("Δ Contribution Margin per Visitor (USD)", fontsize=10, color="#334155")
    ax2.set_ylabel("Density", fontsize=10, color="#334155")
    ax2.grid(axis="y", color="#E2E8F0", linestyle="--", linewidth=0.7)
    ax2.set_axisbelow(True)
    _, y2_max = ax2.get_ylim()
    ax2.set_ylim(0, y2_max * 1.28)
    ax2.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

    stats_box = (
        f"DECISION: {results['decision']}\n"
        f"Welch's t-test p = {results['welch_p_value']:.4e}\n"
        f"Mann-Whitney U p = {results['mannwhitney_p_value']:.4e}\n"
        f"Annual Impact: {_fmt_usd(results['annual_profit_impact_est'], 0)}\n"
        f"(95% CI: {_fmt_usd(results['annual_profit_impact_ci_low'], 0)} to {_fmt_usd(results['annual_profit_impact_ci_high'], 0)})"
    )
    ax2.text(
        0.97,
        0.96,
        stats_box,
        transform=ax2.transAxes,
        va="top",
        ha="right",
        fontsize=8.3,
        fontweight="bold",
        color="#FFFFFF",
        bbox={"boxstyle": "round,pad=0.5", "facecolor": dec_color, "edgecolor": "#0F172A", "linewidth": 0.6},
    )

    fig.suptitle(
        "A/B Repricing Experiment Validation — Loss-Making POD SKUs (+12% Price vs. −4% CVR Elasticity)",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0.0, 1, 0.94])
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    """Run A/B repricing simulation, statistical tests, and save chart/summary."""
    load_dotenv()
    repo_root = get_repo_root()
    parser = argparse.ArgumentParser(description="Validate +12% repricing test on loss-making POD SKUs.")
    parser.add_argument("--local", action="store_true", help="Read data/processed/fact_orders.* offline.")
    parser.add_argument("--visitors", type=int, default=80000, help="Total 30-day experiment sessions.")
    parser.add_argument("--bootstrap-iters", type=int, default=10000, help="Number of bootstrap iterations.")
    parser.add_argument(
        "--output-chart",
        type=Path,
        default=repo_root / "docs" / "assets" / "ab_pricing_results.png",
    )
    parser.add_argument(
        "--output-summary",
        type=Path,
        default=repo_root / "docs" / "assets" / "ab_pricing_summary.json",
    )
    args = parser.parse_args()

    orders_df = load_orders_data(
        local=args.local,
        processed_dir=repo_root / "data" / "processed",
        database_url=os.getenv("DATABASE_URL"),
    )
    loss_skus = identify_loss_making_skus(orders_df)
    exp_df = simulate_ab_experiment(loss_skus, n_visitors=args.visitors, seed=RANDOM_SEED)
    results = run_statistical_tests(exp_df, n_boot=args.bootstrap_iters, seed=RANDOM_SEED)

    plot_ab_results(results, args.output_chart)

    # Save JSON summary (excluding raw 10k bootstrap array)
    serializable = {k: v for k, v in results.items() if k != "bootstrap_diffs"}
    serializable["loss_making_sku_count"] = int(len(loss_skus))
    args.output_summary.parent.mkdir(parents=True, exist_ok=True)
    args.output_summary.write_text(json.dumps(serializable, indent=2) + "\n", encoding="utf-8")

    srm = results["srm"]
    cvr = results["cvr_test"]
    print("\n=== A/B Repricing Experiment Report (Loss-Making SKUs) ===")
    print(f"Target Loss-Making SKUs:    {len(loss_skus)}")
    print(f"Sessions (30d test):        {results['n_total']:,} (Control={srm['n_control']:,}, Variant={srm['n_variant']:,})")
    print(f"SRM Chi-Square:             chi2={srm['chi2_stat']:.4f}, p={srm['p_value']:.4f} -> {'FAIL' if srm['srm_detected'] else 'PASS'}")
    print(f"Conversion Rate:            Control={cvr['cvr_control']:.3%}, Variant={cvr['cvr_variant']:.3%} ({cvr['rel_diff_pct']:+.2f}%, z={cvr['z_stat']:.3f}, p={cvr['p_value']:.4f})")
    print(f"Avg CM / Converting Order:  Control={_fmt_usd(results['cm_control_converted_avg'])}, Variant={_fmt_usd(results['cm_variant_converted_avg'])}")
    print(f"Mean CM / Visitor:          Control={_fmt_usd(results['cm_control_mean'], 4)}, Variant={_fmt_usd(results['cm_variant_mean'], 4)} (Lift={_fmt_usd(results['cm_diff_mean'], 4)})")
    print(f"Welch's t-test:             t={results['welch_t_stat']:.4f}, p={results['welch_p_value']:.4e}")
    print(f"Mann-Whitney U test:        U={results['mannwhitney_u_stat']:.0f}, p={results['mannwhitney_p_value']:.4e}")
    print(f"Bootstrap 95% CI ({args.bootstrap_iters:,}):  [{_fmt_usd(results['bootstrap_ci_low'], 4)}, {_fmt_usd(results['bootstrap_ci_high'], 4)}]")
    print(f"Projected Annual Impact:    {_fmt_usd(results['annual_profit_impact_est'])} (95% CI: {_fmt_usd(results['annual_profit_impact_ci_low'])} to {_fmt_usd(results['annual_profit_impact_ci_high'])})")
    print(f"\n>>> DECISION: {results['decision']} — {results['decision_rationale']}")
    print(f"Saved chart:   {args.output_chart}")
    print(f"Saved summary: {args.output_summary}")


if __name__ == "__main__":
    main()
