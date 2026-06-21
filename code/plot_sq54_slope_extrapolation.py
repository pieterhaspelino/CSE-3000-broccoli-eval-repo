"""
plot_sq54_slope_extrapolation.py - slope figure for the SQ5.4 discussion.

Shows the measured test-MAE vs sizing-MAE ε relationship together with the
per-fold linear fit, overlaid with a dotted *extrapolation* of that fit into
the region (ε < 2 mm) where no experimental support exists.

Produces a 2-panel figure in results/figures/:
  - Top:    Overall test MAE
  - Bottom: Stratified by plant-size bin (small / medium / large)

Solid line  = least-squares fit on the operational range (ε ≥ 2 mm).
Dotted line = same fit, but in the unsupported region (ε < 2 mm).
Shaded band = 95% CI from the 10-fold per-fold slope/intercept spread.

Run:
    conda activate broccoli
    python 04_Experiments/scripts/plot_sq54_slope_extrapolation.py
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- paths ----------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT = os.path.normpath(os.path.join(_HERE, "..", ".."))
SUMMARY_CSV  = os.path.join(_PROJECT, "04_Experiments", "results",
                            "sq54_training_noise_summary.csv")
PER_FOLD_CSV = os.path.join(_PROJECT, "04_Experiments", "results",
                            "sq54_training_noise_per_fold.csv")
FIG_DIR      = os.path.join(_PROJECT, "04_Experiments", "results", "figures")

# Operational range used to fit the slope (mm)
OP_MIN_EPS = 2.0

# No reference markers: this x-axis is *additional* injected noise on top of
# Mateijsen's existing labels, so absolute sizing-MAE values (MRCNN 12.4 mm,
# ORCNN 8.6 mm, Mateijsen ~1.1 mm) do not share a coordinate system with it.
MARKERS = {}

STRATA = {
    "Overall":          dict(col="test_mae_mean",                color="#1f77b4"),
    "Small (<5 cm)":    dict(col="test_mae_small (<5cm)",        color="#1f77b4"),
    "Medium (5–10 cm)": dict(col="test_mae_medium (5-10cm)",     color="#ff7f0e"),
    "Large (>10 cm)":   dict(col="test_mae_large (>10cm)",       color="#9467bd"),
}


def fit_per_fold(per_fold: pd.DataFrame, col: str):
    """Fit a line eps>=OP_MIN_EPS per fold, return per-fold slopes/intercepts."""
    slopes, intercepts = [], []
    sub = per_fold[per_fold["sizing_mae_mm"] >= OP_MIN_EPS]
    for fold, g in sub.groupby("fold"):
        g = g.sort_values("sizing_mae_mm")
        m, b = np.polyfit(g["sizing_mae_mm"].values, g[col].values, 1)
        slopes.append(m); intercepts.append(b)
    return np.array(slopes), np.array(intercepts)


def draw_panel(ax, df, per_fold, strata, title, ylabel):
    """Plot data + fit + extrapolation for a (possibly multi-line) panel."""
    eps_data = df["sizing_mae_mm"].values
    eps_full = np.linspace(0.0, eps_data.max() + 0.5, 400)
    eps_supp = eps_full[eps_full >= OP_MIN_EPS]
    eps_extr = eps_full[eps_full <= OP_MIN_EPS]

    for label, spec in strata.items():
        col = spec["col"]; color = spec["color"]

        # Per-fold fit -> mean line and 95% CI bands
        slopes, intercepts = fit_per_fold(per_fold, col)
        m_mean = slopes.mean(); b_mean = intercepts.mean()
        # CI band from quantiles of fold predictions at each eps
        preds_folds = np.outer(slopes, eps_full) + intercepts[:, None]
        lo = np.quantile(preds_folds, 0.025, axis=0)
        hi = np.quantile(preds_folds, 0.975, axis=0)

        y_supp = m_mean * eps_supp + b_mean
        y_extr = m_mean * eps_extr + b_mean

        # CI band (light, full range)
        ax.fill_between(eps_full, lo, hi, color=color, alpha=0.12,
                        linewidth=0)

        # Measured data points
        y_obs = df[col].values
        ax.scatter(eps_data, y_obs, s=36, color=color, edgecolor="white",
                   linewidth=0.8, zorder=5, label=f"{label} (measured)")

        # Solid fit line in supported range
        ax.plot(eps_supp, y_supp, color=color, linewidth=2.0, zorder=4,
                label=f"{label} fit (ε≥{OP_MIN_EPS:.0f} mm)")

        # Dotted extrapolation in unsupported range
        ax.plot(eps_extr, y_extr, color=color, linewidth=2.0,
                linestyle=(0, (1.5, 1.5)), zorder=4,
                label=f"{label} extrapolation (ε<{OP_MIN_EPS:.0f} mm)")

    # Shade region where the *dotted extrapolation line* lacks experimental
    # support. Note: the four leftmost data points (ε ≤ 1.5 mm) are real
    # measurements; what is unsupported here is the linear trend below ε = 2 mm,
    # not the presence of data.
    ymin, ymax = ax.get_ylim()
    ax.axvspan(0, OP_MIN_EPS, color="grey", alpha=0.05, zorder=0)
    ax.text(OP_MIN_EPS / 2, ymax - 0.02 * (ymax - ymin),
            "linear extrapolation\n(no fit support)",
            ha="center", va="top", fontsize=8, color="grey",
            style="italic")

    # NOTE: no MRCNN/ORCNN/Mateijsen markers on this axis.
    # The x-axis is *injected* sizing MAE relative to Mateijsen's labels, so
    # absolute sizing-MAE numbers (MRCNN 12.4 mm, ORCNN 8.6 mm, etc.) do not
    # share its coordinate system and would be misleading to plot here.
    for label, (x, color) in MARKERS.items():
        ax.axvline(x, color=color, linestyle="--", linewidth=1.0, alpha=0.6)
        ax.text(x, ax.get_ylim()[1] - 0.04 * (ymax - ymin), label,
                rotation=90, va="top", ha="right", fontsize=8, color=color,
                alpha=0.85)

    ax.set_xlabel(
        r"Injected sizing MAE $\varepsilon$ added to Mateijsen's labels (mm)",
        fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=12)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.set_xlim(-0.3, eps_data.max() + 0.5)
    ax.tick_params(labelsize=10)


def main():
    df       = pd.read_csv(SUMMARY_CSV).sort_values("sizing_mae_mm").reset_index(drop=True)
    per_fold = pd.read_csv(PER_FOLD_CSV)

    os.makedirs(FIG_DIR, exist_ok=True)

    fig, axes = plt.subplots(2, 1, figsize=(8.5, 10.0), constrained_layout=True)

    # Top panel: overall only (cleaner read)
    draw_panel(
        axes[0], df, per_fold,
        strata={"Overall": STRATA["Overall"]},
        title="MLP test MAE vs added training-label noise - overall",
        ylabel="Test MAE on held-out plants (cm)",
    )
    axes[0].legend(loc="lower right", fontsize=8, framealpha=0.95)

    # Bottom panel: stratified
    draw_panel(
        axes[1], df, per_fold,
        strata={k: v for k, v in STRATA.items() if k != "Overall"},
        title="MLP test MAE vs added training-label noise - stratified by plant size",
        ylabel="Test MAE on held-out plants (cm)",
    )
    axes[1].legend(loc="center right", fontsize=8, framealpha=0.95, ncol=1)

    # Single explanatory footer note across the whole figure.
    fig.text(
        0.5, -0.005,
        "ε is *additional* noise injected on top of Mateijsen's pre-existing "
        "sizing labels - not absolute label MAE vs ground truth.\n"
        "Mateijsen's own labels already carry some unknown noise "
        "(within-track precision SD = 0.14 cm ≈ 1.12 mm MAE under a Gaussian "
        "assumption, plus a systematic depth-at-centre bias he flags in §8.1).\n"
        "Absolute sizing-MAE values from other pipelines (e.g. MRCNN 12.4 mm, "
        "ORCNN 8.6 mm) do not share this coordinate system and are intentionally "
        "omitted from the plot.",
        ha="center", va="top", fontsize=8.5, color="#444444", wrap=True,
    )

    out = os.path.join(FIG_DIR, "sq54_fig4_slope_with_extrapolation.png")
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
