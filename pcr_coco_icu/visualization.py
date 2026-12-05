"""Visualization module for PCR-COCO ICU calibration and simulation.

Generates calibration validation plots, simulation dynamics plots,
and policy comparison plots. All plots use Agg backend for headless safety.

Publication quality: 300 DPI default, PDF/SVG/PNG support, consistent style.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Publication Style Setup
# ---------------------------------------------------------------------------
PUB_DPI = 300
PUB_FORMAT = "pdf"  # "pdf", "svg", or "png"

_PUB_RC = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "lines.linewidth": 1.5,
    "axes.linewidth": 0.8,
    "grid.linewidth": 0.5,
    "figure.dpi": PUB_DPI,
    "savefig.dpi": PUB_DPI,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
}


def set_publication_style() -> None:
    """Apply consistent publication-grade matplotlib settings."""
    plt.rcParams.update(_PUB_RC)


def _save_fig(fig: plt.Figure, save_path: Optional[str], fmt: str = PUB_FORMAT) -> None:
    """Save figure in publication format (PDF/SVG/PNG at 300 DPI)."""
    if save_path:
        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        # Always save PNG for preview
        fig.savefig(str(p), dpi=PUB_DPI)
        # Also save in publication format if different
        if fmt != "png":
            pub_path = p.with_suffix(f".{fmt}")
            fig.savefig(str(pub_path), dpi=PUB_DPI)


# ---------------------------------------------------------------------------
# Calibration Validation Plots
# ---------------------------------------------------------------------------

def plot_arrival_pattern(
    calibrated_rates: List[float],
    save_path: Optional[str] = None,
) -> None:
    """Plot MIMIC-III hourly arrival rates vs synthetic sinusoid."""
    hours = np.arange(24)
    synthetic = 2.0 + 2.0 * np.sin(2 * np.pi * hours / 24.0)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(hours, calibrated_rates, "o-", label="MIMIC-III calibrated", color="steelblue")
    ax.plot(hours, synthetic, "s--", label="Synthetic sinusoid", color="coral")
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Mean Arrival Rate")
    ax.set_title("Arrival Pattern: MIMIC-III vs Synthetic")
    ax.legend()
    ax.set_xticks(hours)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        _save_fig(fig, save_path)
    plt.close(fig)


def plot_los_cdf(
    los_lognormal_params: Dict[str, List[float]],
    save_path: Optional[str] = None,
) -> None:
    """Plot LOS CDF: calibrated lognormal vs synthetic for each severity bucket."""
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.linspace(1, 500, 500)

    colors = {"low": "green", "medium": "orange", "high": "red"}
    for bucket, params in los_lognormal_params.items():
        mu, sigma = params[0], params[1]
        try:
            from scipy.stats import lognorm
            cdf = lognorm.cdf(x, s=sigma, scale=np.exp(mu))
        except ImportError:
            cdf = 1.0 / (1.0 + np.exp(-(np.log(x) - mu) / sigma))
        ax.plot(x, cdf, label=f"Calibrated ({bucket})", color=colors.get(bucket, "blue"))

    # Synthetic reference (DummyLOSModel: cv=0.5, base ~24h)
    mu_syn = np.log(24) - 0.5 * np.log(1 + 0.5**2)
    sigma_syn = np.sqrt(np.log(1 + 0.5**2))
    try:
        from scipy.stats import lognorm
        cdf_syn = lognorm.cdf(x, s=sigma_syn, scale=np.exp(mu_syn))
    except ImportError:
        cdf_syn = 1.0 / (1.0 + np.exp(-(np.log(x) - mu_syn) / sigma_syn))
    ax.plot(x, cdf_syn, "k--", label="Synthetic (base 24h)", linewidth=2)

    ax.set_xlabel("LOS (hours)")
    ax.set_ylabel("CDF")
    ax.set_title("LOS Distribution: Calibrated vs Synthetic")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        _save_fig(fig, save_path)
    plt.close(fig)


def plot_mortality_by_severity(
    mortality_by_severity_bucket: Dict[str, float],
    save_path: Optional[str] = None,
) -> None:
    """Plot grouped bars of mortality rate by severity bucket."""
    buckets = ["low", "medium", "high"]
    calibrated = [mortality_by_severity_bucket.get(b, 0) for b in buckets]
    # Synthetic reference from DummyMortalityModel
    synthetic = [0.1 + 0.7 * 0.2, 0.1 + 0.7 * 0.5, 0.1 + 0.7 * 0.8]

    x = np.arange(len(buckets))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width / 2, calibrated, width, label="MIMIC-III calibrated", color="steelblue")
    ax.bar(x + width / 2, synthetic, width, label="Synthetic", color="coral")
    ax.set_xlabel("Severity Bucket")
    ax.set_ylabel("Mortality Rate")
    ax.set_title("Mortality by Severity: Calibrated vs Synthetic")
    ax.set_xticks(x)
    ax.set_xticklabels(buckets)
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        _save_fig(fig, save_path)
    plt.close(fig)


def plot_acuity_pie(
    calibrated_fractions: Dict[str, float],
    save_path: Optional[str] = None,
) -> None:
    """Side-by-side pie charts: calibrated vs synthetic acuity distribution."""
    labels = ["critical", "serious", "stable"]
    cal_vals = [calibrated_fractions.get(l, 0) for l in labels]
    syn_vals = [0.2, 0.5, 0.3]  # From synthetic_patients
    colors = ["#e74c3c", "#f39c12", "#2ecc71"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.pie(cal_vals, labels=labels, autopct="%1.1f%%", colors=colors)
    ax1.set_title("MIMIC-III Calibrated")
    ax2.pie(syn_vals, labels=labels, autopct="%1.1f%%", colors=colors)
    ax2.set_title("Synthetic")
    fig.suptitle("Acuity Distribution Comparison")
    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        _save_fig(fig, save_path)
    plt.close(fig)


def plot_severity_distribution(
    severity_beta_a: float,
    severity_beta_b: float,
    save_path: Optional[str] = None,
) -> None:
    """Histogram of synthetic samples + fitted Beta PDF."""
    x = np.linspace(0.01, 0.99, 200)
    try:
        from scipy.stats import beta as beta_dist
        pdf = beta_dist.pdf(x, severity_beta_a, severity_beta_b)
    except ImportError:
        # rough approximation
        pdf = x ** (severity_beta_a - 1) * (1 - x) ** (severity_beta_b - 1)
        pdf = pdf / (np.sum(pdf) * (x[1] - x[0]))

    # Draw samples for histogram
    rng = np.random.default_rng(42)
    samples = rng.beta(severity_beta_a, severity_beta_b, size=5000)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(samples, bins=50, density=True, alpha=0.5, color="steelblue", label="Samples")
    ax.plot(x, pdf, "r-", linewidth=2, label=f"Beta({severity_beta_a:.2f}, {severity_beta_b:.2f})")
    ax.set_xlabel("Severity Score")
    ax.set_ylabel("Density")
    ax.set_title("Severity Distribution (Calibrated Beta)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        _save_fig(fig, save_path)
    plt.close(fig)


def plot_los_empirical_vs_fitted(
    empirical_data: Dict[str, "np.ndarray"],
    fitted_params: Dict[str, List[float]],
    save_path: Optional[str] = None,
) -> None:
    """Empirical CDF vs fitted lognormal CDF, one subplot per bucket."""
    buckets = [b for b in fitted_params if b in empirical_data]
    if not buckets:
        return

    n_cols = min(3, len(buckets))
    n_rows = (len(buckets) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows), squeeze=False)

    for idx, bucket in enumerate(buckets):
        ax = axes[idx // n_cols][idx % n_cols]
        data = empirical_data[bucket]
        mu, sigma = fitted_params[bucket][0], fitted_params[bucket][1]

        # Empirical CDF (step function)
        sorted_data = np.sort(data)
        ecdf = np.arange(1, len(sorted_data) + 1) / len(sorted_data)
        ax.step(sorted_data, ecdf, where="post", label="Empirical", color="steelblue", linewidth=1.5)

        # Fitted lognormal CDF
        x = np.linspace(max(0.1, sorted_data.min() * 0.5), sorted_data.max() * 1.2, 300)
        try:
            from scipy.stats import lognorm as lognorm_dist
            cdf = lognorm_dist.cdf(x, s=sigma, scale=np.exp(mu))
        except ImportError:
            cdf = 1.0 / (1.0 + np.exp(-(np.log(np.maximum(x, 0.01)) - mu) / sigma))
        ax.plot(x, cdf, "r-", label="Fitted lognormal", linewidth=1.5)

        ax.set_title(f"Bucket: {bucket}")
        ax.set_xlabel("LOS (hours)")
        ax.set_ylabel("CDF")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    # Hide unused subplots
    for idx in range(len(buckets), n_rows * n_cols):
        axes[idx // n_cols][idx % n_cols].set_visible(False)

    fig.suptitle("LOS: Empirical vs Fitted CDF", fontsize=12)
    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        _save_fig(fig, save_path)
    plt.close(fig)


def plot_los_qq(
    empirical_data: Dict[str, "np.ndarray"],
    fitted_params: Dict[str, List[float]],
    save_path: Optional[str] = None,
) -> None:
    """Q-Q plot of empirical vs theoretical quantiles per bucket."""
    buckets = [b for b in fitted_params if b in empirical_data]
    if not buckets:
        return

    n_cols = min(3, len(buckets))
    n_rows = (len(buckets) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows), squeeze=False)

    for idx, bucket in enumerate(buckets):
        ax = axes[idx // n_cols][idx % n_cols]
        data = np.sort(empirical_data[bucket])
        mu, sigma = fitted_params[bucket][0], fitted_params[bucket][1]
        n = len(data)

        # Theoretical quantiles
        probs = (np.arange(1, n + 1) - 0.5) / n
        try:
            from scipy.stats import lognorm as lognorm_dist
            theoretical = lognorm_dist.ppf(probs, s=sigma, scale=np.exp(mu))
        except ImportError:
            theoretical = np.exp(mu + sigma * np.log(probs / (1 - probs)))

        ax.scatter(theoretical, data, s=6, alpha=0.5, color="steelblue")
        # 45-degree reference line
        lo = min(theoretical.min(), data.min())
        hi = max(theoretical.max(), data.max())
        ax.plot([lo, hi], [lo, hi], "r--", linewidth=1, label="y=x")

        ax.set_title(f"Q-Q: {bucket}")
        ax.set_xlabel("Theoretical quantiles")
        ax.set_ylabel("Empirical quantiles")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    for idx in range(len(buckets), n_rows * n_cols):
        axes[idx // n_cols][idx % n_cols].set_visible(False)

    fig.suptitle("LOS Q-Q Plots", fontsize=12)
    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        _save_fig(fig, save_path)
    plt.close(fig)


def plot_calibration_dashboard(
    profile: Any,
    output_dir: str = "plots/calibration",
) -> None:
    """Generate all calibration validation plots."""
    d = Path(output_dir)
    d.mkdir(parents=True, exist_ok=True)
    plot_arrival_pattern(profile.arrival_rates_by_hour, str(d / "arrival_pattern.png"))
    # Use 5-bucket params if available, else 3-bucket
    los_params = getattr(profile, "los_lognormal_params_5", {}) or profile.los_lognormal_params
    plot_los_cdf(los_params, str(d / "los_cdf.png"))
    plot_mortality_by_severity(profile.mortality_by_severity_bucket, str(d / "mortality_by_severity.png"))
    plot_acuity_pie(profile.acuity_fractions, str(d / "acuity_pie.png"))
    plot_severity_distribution(profile.severity_beta_a, profile.severity_beta_b, str(d / "severity_distribution.png"))


# ---------------------------------------------------------------------------
# Simulation Dynamics Plots
# ---------------------------------------------------------------------------

def plot_occupancy_timeline(
    timeseries: Dict[str, List[Any]],
    save_path: Optional[str] = None,
) -> None:
    """Per-unit occupancy line plot over hours."""
    hours = timeseries["hour"]
    occ_data = timeseries["occupancy_by_unit"]
    if not occ_data:
        return

    units = sorted(occ_data[0].keys())
    fig, ax = plt.subplots(figsize=(12, 5))
    for u in units:
        vals = [d.get(u, 0) for d in occ_data]
        ax.plot(hours, vals, label=u)
    ax.axhline(y=1.0, color="red", linestyle="--", alpha=0.5, label="Full capacity")
    ax.set_xlabel("Hour")
    ax.set_ylabel("Occupancy Fraction")
    ax.set_title("ICU Occupancy by Unit")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        _save_fig(fig, save_path)
    plt.close(fig)


def plot_queue_depth(
    timeseries: Dict[str, List[Any]],
    save_path: Optional[str] = None,
) -> None:
    """Area plot of queue depth with arrival overlay."""
    hours = timeseries["hour"]
    queue = timeseries["queue_depth"]
    arrivals = timeseries["arrivals"]

    fig, ax1 = plt.subplots(figsize=(12, 5))
    ax1.fill_between(hours, queue, alpha=0.4, color="steelblue", label="Queue depth")
    ax1.set_xlabel("Hour")
    ax1.set_ylabel("Queue Depth", color="steelblue")
    ax1.tick_params(axis="y", labelcolor="steelblue")

    ax2 = ax1.twinx()
    ax2.bar(hours, arrivals, alpha=0.3, color="coral", label="Arrivals", width=0.8)
    ax2.set_ylabel("Arrivals", color="coral")
    ax2.tick_params(axis="y", labelcolor="coral")

    ax1.set_title("Queue Depth and Arrivals Over Time")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        _save_fig(fig, save_path)
    plt.close(fig)


def plot_deaths_averted_cumulative(
    timeseries: Dict[str, List[Any]],
    save_path: Optional[str] = None,
) -> None:
    """Cumulative deaths averted line plot."""
    hours = timeseries["hour"]
    deaths = timeseries["deaths_averted_cumulative"]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(hours, deaths, "g-", linewidth=2)
    ax.fill_between(hours, deaths, alpha=0.2, color="green")
    ax.set_xlabel("Hour")
    ax.set_ylabel("Cumulative Deaths Averted (proxy)")
    ax.set_title("Cumulative Deaths Averted Over Time")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        _save_fig(fig, save_path)
    plt.close(fig)


def plot_wait_time_boxplot(
    wait_times_by_acuity: Dict[str, List[float]],
    save_path: Optional[str] = None,
) -> None:
    """Box plot of wait times by acuity tier."""
    tiers = ["critical", "serious", "stable"]
    data = [wait_times_by_acuity.get(t, [0]) for t in tiers]

    fig, ax = plt.subplots(figsize=(8, 5))
    bp = ax.boxplot(data, labels=tiers, patch_artist=True)
    colors = ["#e74c3c", "#f39c12", "#2ecc71"]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    ax.set_xlabel("Acuity Tier")
    ax.set_ylabel("Wait Time (hours)")
    ax.set_title("Wait Time Distribution by Acuity")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        _save_fig(fig, save_path)
    plt.close(fig)


def plot_shadow_price_evolution(
    timeseries: Dict[str, List[Any]],
    save_path: Optional[str] = None,
) -> None:
    """Per-unit shadow price lines over time."""
    hours = timeseries["hour"]
    sp_data = timeseries["shadow_prices"]
    if not sp_data:
        return

    units = sorted(sp_data[0].keys())
    fig, ax = plt.subplots(figsize=(10, 5))
    for u in units:
        vals = [d.get(u, 1.0) for d in sp_data]
        ax.plot(hours, vals, label=u)
    ax.set_xlabel("Hour")
    ax.set_ylabel("Shadow Price")
    ax.set_title("Shadow Price Evolution by Unit")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        _save_fig(fig, save_path)
    plt.close(fig)


def plot_bandit_weight_evolution(
    timeseries: Dict[str, List[Any]],
    save_path: Optional[str] = None,
) -> None:
    """Stacked area plot of bandit weight components (w1..w4)."""
    hours = timeseries["hour"]
    weights = timeseries["bandit_weights"]
    if not weights:
        return

    w_arr = np.array(weights)
    labels = ["w1 (utility)", "w2 (PCR)", "w3 (COCO)", "w4 (ops)"]
    colors = ["#2ecc71", "#e74c3c", "#3498db", "#f39c12"]

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.stackplot(hours, w_arr.T, labels=labels, colors=colors, alpha=0.7)
    ax.set_xlabel("Hour")
    ax.set_ylabel("Weight Value")
    ax.set_title("Bandit Weight Evolution")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        _save_fig(fig, save_path)
    plt.close(fig)


def plot_occupancy_heatmap(
    timeseries: Dict[str, List[Any]],
    save_path: Optional[str] = None,
) -> None:
    """Occupancy heatmap over time (unit x hour)."""
    hours = timeseries["hour"]
    occ_data = timeseries["occupancy_by_unit"]
    if not occ_data:
        return

    units = sorted(occ_data[0].keys())
    matrix = np.zeros((len(units), len(hours)))
    for t_idx, occ in enumerate(occ_data):
        for u_idx, u in enumerate(units):
            matrix[u_idx, t_idx] = occ.get(u, 0)

    fig, ax = plt.subplots(figsize=(14, 4))
    im = ax.imshow(matrix, aspect="auto", cmap="YlOrRd", interpolation="nearest")
    ax.set_yticks(range(len(units)))
    ax.set_yticklabels(units)
    ax.set_xlabel("Hour")
    ax.set_title("Occupancy Heatmap (Unit x Time)")
    plt.colorbar(im, ax=ax, label="Occupancy")
    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        _save_fig(fig, save_path)
    plt.close(fig)


def plot_simulation_dashboard(
    timeseries: Dict[str, List[Any]],
    output_dir: str = "plots/sim",
) -> None:
    """Generate all simulation dynamics plots."""
    d = Path(output_dir)
    d.mkdir(parents=True, exist_ok=True)
    plot_occupancy_timeline(timeseries, str(d / "occupancy_timeline.png"))
    plot_queue_depth(timeseries, str(d / "queue_depth.png"))
    plot_deaths_averted_cumulative(timeseries, str(d / "deaths_averted_cumulative.png"))
    plot_shadow_price_evolution(timeseries, str(d / "shadow_price_evolution.png"))
    plot_bandit_weight_evolution(timeseries, str(d / "bandit_weight_evolution.png"))
    plot_occupancy_heatmap(timeseries, str(d / "occupancy_heatmap.png"))


# ---------------------------------------------------------------------------
# Policy Comparison Plots
# ---------------------------------------------------------------------------

def plot_policy_comparison(
    results: Dict[str, Dict[str, float]],
    save_path: Optional[str] = None,
) -> None:
    """Grouped bar chart comparing policy metrics.

    Args:
        results: Dict mapping policy name to metrics dict.
    """
    if not results:
        return

    metrics_to_show = [
        "deaths_averted_proxy",
        "avg_wait_critical",
        "overtime_proxy",
        "total_patients_served",
    ]
    policies = list(results.keys())
    n_metrics = len(metrics_to_show)
    n_policies = len(policies)

    fig, axes = plt.subplots(1, n_metrics, figsize=(5 * n_metrics, 5))
    if n_metrics == 1:
        axes = [axes]

    colors = plt.cm.Set2(np.linspace(0, 1, n_policies))

    for ax, metric in zip(axes, metrics_to_show):
        vals = [results[p].get(metric, 0) for p in policies]
        bars = ax.bar(range(n_policies), vals, color=colors)
        ax.set_xticks(range(n_policies))
        ax.set_xticklabels(policies, rotation=45, ha="right", fontsize=8)
        ax.set_title(metric.replace("_", " ").title(), fontsize=10)
        ax.grid(alpha=0.3, axis="y")

    fig.suptitle("Policy Comparison", fontsize=14)
    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        _save_fig(fig, save_path)
    plt.close(fig)


def plot_policy_radar(
    results: Dict[str, Dict[str, float]],
    save_path: Optional[str] = None,
) -> None:
    """Radar/spider chart comparing policies across normalized metrics.

    Args:
        results: Dict mapping policy name to metrics dict.
    """
    if not results:
        return

    metrics = [
        "deaths_averted_proxy",
        "avg_wait_critical",
        "equity_gini",
        "overtime_proxy",
        "total_patients_served",
    ]
    policies = list(results.keys())

    # Normalize each metric to [0, 1]
    raw = {m: [results[p].get(m, 0) for p in policies] for m in metrics}
    normalized: Dict[str, List[float]] = {}
    for m in metrics:
        vals = raw[m]
        mn, mx = min(vals), max(vals)
        rng = mx - mn if mx != mn else 1.0
        # For metrics where lower is better, invert
        if m in ("avg_wait_critical", "equity_gini", "overtime_proxy"):
            normalized[m] = [1.0 - (v - mn) / rng for v in vals]
        else:
            normalized[m] = [(v - mn) / rng for v in vals]

    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    colors = plt.cm.Set1(np.linspace(0, 1, len(policies)))

    for i, policy in enumerate(policies):
        values = [normalized[m][i] for m in metrics]
        values += values[:1]
        ax.plot(angles, values, "o-", color=colors[i], label=policy, linewidth=2)
        ax.fill(angles, values, alpha=0.1, color=colors[i])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([m.replace("_", "\n") for m in metrics], fontsize=8)
    ax.set_title("Policy Comparison (Radar)", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        _save_fig(fig, save_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Publication Figures (Paper Section VI)
# ---------------------------------------------------------------------------

def plot_pareto_tradeoff(
    results: Dict[str, Dict[str, float]],
    x_metric: str = "deaths_averted_proxy",
    y_metric: str = "equity_gini",
    save_path: Optional[str] = None,
) -> None:
    """Pareto trade-off scatter: two objectives, one point per policy.

    Args:
        results: Dict mapping policy name to metrics dict.
        x_metric: Metric for x-axis (higher is better assumed).
        y_metric: Metric for y-axis (lower is better assumed).
        save_path: Output path.
    """
    set_publication_style()
    if not results:
        return

    fig, ax = plt.subplots(figsize=(7, 5))
    colors = plt.cm.Set1(np.linspace(0, 1, len(results)))
    markers = ["o", "s", "^", "D", "v", "P", "X", "*"]

    for i, (name, m) in enumerate(results.items()):
        x = m.get(x_metric, 0)
        y = m.get(y_metric, 0)
        ax.scatter(x, y, color=colors[i], marker=markers[i % len(markers)],
                   s=120, label=name, zorder=5, edgecolors="black", linewidths=0.5)

    ax.set_xlabel(x_metric.replace("_", " ").title())
    ax.set_ylabel(y_metric.replace("_", " ").title())
    ax.set_title("Multi-Objective Trade-off (Pareto Front)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if save_path:
        _save_fig(fig, save_path)
    plt.close(fig)


def plot_multi_seed_comparison(
    experiment_results: Dict[str, Any],
    metric: str = "deaths_averted_proxy",
    save_path: Optional[str] = None,
) -> None:
    """Bar chart with error bars (95% CI) for multi-seed comparison.

    Args:
        experiment_results: Dict mapping policy name to ExperimentResult-like dict
            with keys 'mean', 'ci_lower', 'ci_upper'.
        metric: KPI metric to plot.
        save_path: Output path.
    """
    set_publication_style()
    if not experiment_results:
        return

    policies = list(experiment_results.keys())
    means = [experiment_results[p]["mean"].get(metric, 0) for p in policies]
    ci_lo = [experiment_results[p]["ci_lower"].get(metric, 0) for p in policies]
    ci_hi = [experiment_results[p]["ci_upper"].get(metric, 0) for p in policies]
    errors_lo = [m - lo for m, lo in zip(means, ci_lo)]
    errors_hi = [hi - m for m, hi in zip(means, ci_hi)]

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = plt.cm.Set2(np.linspace(0, 1, len(policies)))
    x = np.arange(len(policies))
    bars = ax.bar(x, means, yerr=[errors_lo, errors_hi],
                  capsize=4, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(policies, rotation=30, ha="right")
    ax.set_ylabel(metric.replace("_", " ").title())
    ax.set_title(f"{metric.replace('_', ' ').title()} (mean ± 95% CI)")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    if save_path:
        _save_fig(fig, save_path)
    plt.close(fig)


def plot_load_regime_comparison(
    regime_results: Dict[str, Dict[str, Any]],
    metric: str = "deaths_averted_proxy",
    save_path: Optional[str] = None,
) -> None:
    """Grouped bar chart across load regimes with CI bands.

    Args:
        regime_results: Dict[regime_name, Dict[policy_name, ExperimentResult-dict]].
        metric: KPI metric to plot.
        save_path: Output path.
    """
    set_publication_style()
    if not regime_results:
        return

    regimes = list(regime_results.keys())
    first_regime = next(iter(regime_results.values()))
    policies = list(first_regime.keys())

    fig, ax = plt.subplots(figsize=(10, 5))
    n_regimes = len(regimes)
    n_policies = len(policies)
    width = 0.8 / n_policies
    x = np.arange(n_regimes)
    colors = plt.cm.Set2(np.linspace(0, 1, n_policies))

    for j, policy in enumerate(policies):
        means = []
        errs_lo = []
        errs_hi = []
        for regime in regimes:
            r = regime_results[regime].get(policy, {})
            m = r.get("mean", {}).get(metric, 0)
            lo = r.get("ci_lower", {}).get(metric, 0)
            hi = r.get("ci_upper", {}).get(metric, 0)
            means.append(m)
            errs_lo.append(m - lo)
            errs_hi.append(hi - m)
        offset = (j - n_policies / 2 + 0.5) * width
        ax.bar(x + offset, means, width, yerr=[errs_lo, errs_hi],
               label=policy, color=colors[j], capsize=3,
               edgecolor="black", linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels(regimes)
    ax.set_xlabel("Load Regime")
    ax.set_ylabel(metric.replace("_", " ").title())
    ax.set_title(f"{metric.replace('_', ' ').title()} Across Load Regimes")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    if save_path:
        _save_fig(fig, save_path)
    plt.close(fig)
