"""
plot_sq54_figures.py - produce the three SQ5.4 figures for the paper.

Reads results/sq54_training_noise_summary.csv (produced by
run_sq54_training_noise_sweep.py) and outputs three PNG figures to
results/figures/:

    Figure 1 - test MAE vs sizing-MAE ε, with MRCNN/ORCNN markers and
               95% CI shaded band. The operational sensitivity curve.

    Figure 2 - stratified test MAE per plant size bin (small/medium/large)
               vs ε. Shows the noise-effect is concentrated on small heads.

    Figure 3 - drift above init-noise floor vs ε. The methodologically
               clean "what training noise specifically contributes" view.

All figures use sober colours, consistent ε grid, MRCNN/ORCNN vertical
markers at 12.4 mm and 8.6 mm, and 95% CI shading.

Run:
    conda activate broccoli
    python 04_Experiments/scripts/plot_sq54_figures.py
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
SUMMARY_CSV = os.path.join(_PROJECT, "04_Experiments", "results",
                           "sq54_training_noise_summary.csv")
FIG_DIR     = os.path.join(_PROJECT, "04_Experiments", "results", "figures")

# Blok operating points
BLOK_OPERATING = {
    "ORCNN (8.6 mm)":  8.6,
    "MRCNN (12.4 mm)": 12.4,
}
BLOK_COLORS = {
    "ORCNN (8.6 mm)":  "#2ca02c",  # green
    "MRCNN (12.4 mm)": "#d62728",  # red
}

SIZE_BIN_LABELS = ["small (<5cm)", "medium (5-10cm)", "large (>10cm)"]
SIZE_BIN_COLORS = {
    "small (<5cm)":     "#1f77b4",  # blue
    "medium (5-10cm)":  "#ff7f0e",  # orange
    "large (>10cm)":    "#9467bd",  # purple
}


def setup_axes(ax, title, ylabel, units="cm"):
    ax.set_xlabel(r"Training-label sizing MAE $\varepsilon$ (mm)", fontsize=11)
    ax.set_ylabel(ylabel + f" ({units})", fontsize=11)
    ax.set_title(title, fontsize=12)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.tick_params(labelsize=10)
    # Blok operating-point vertical markers
    for label, mae in BLOK_OPERATING.items():
        ax.axvline(mae, color=BLOK_COLORS[label], linestyle="--",
                   linewidth=1.0, alpha=0.7)
    # Legend entries for operating points
    handles = [plt.Line2D([0], [0], color=BLOK_COLORS[l], linestyle="--",
                          linewidth=1.0, label=l)
               for l in BLOK_OPERATING]
    return handles


# ---- main -----------------------------------------------------------------
def main():
    print(f"Reading: {SUMMARY_CSV}")
    df = pd.read_csv(SUMMARY_CSV).sort_values("sizing_mae_mm").reset_index(drop=True)
    print(f"  → {len(df)} ε levels, columns: {list(df.columns)[:10]}...")

    os.makedirs(FIG_DIR, exist_ok=True)
    eps = df["sizing_mae_mm"].values

    # ====================================================================
    # Figure 1: test MAE vs ε with 95% CI band
    # ====================================================================
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    extra_handles = setup_axes(
        ax, "MLP test MAE vs sizing-pipeline MAE",
        "Test MAE on Mateijsen's held-out set"
    )

    mean = df["test_mae_mean"].values
    lo   = df["test_mae_lo"].values
    hi   = df["test_mae_hi"].values
    ax.fill_between(eps, lo, hi, alpha=0.2, color="#1f77b4",
                    label=r"95% cluster-bootstrap CI")
    ax.plot(eps, mean, marker="o", color="#1f77b4",
            linewidth=2.0, label="CV-averaged mean")

    # operating-point text annotations
    for label, mae in BLOK_OPERATING.items():
        y_at_mae = float(np.interp(mae, eps, mean))
        ax.annotate(f"{y_at_mae:.3f} cm", xy=(mae, y_at_mae),
                    xytext=(mae + 0.5, y_at_mae - 0.04),
                    fontsize=9, color=BLOK_COLORS[label])

    handles = ax.get_legend_handles_labels()[0] + extra_handles
    ax.legend(handles=handles, loc="lower right", fontsize=9, framealpha=0.95)
    ax.set_xlim(eps.min() - 0.3, eps.max() + 0.3)
    plt.tight_layout()
    out1 = os.path.join(FIG_DIR, "sq54_fig1_test_mae_vs_eps.png")
    plt.savefig(out1, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out1}")

    # ====================================================================
    # Figure 2: stratified test MAE per size bin
    # ====================================================================
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    extra_handles = setup_axes(
        ax, "MLP test MAE stratified by plant-size bin",
        "Test MAE on held-out plants"
    )

    for bin_label in SIZE_BIN_LABELS:
        col = f"test_mae_{bin_label}"
        if col not in df.columns or df[col].isna().all():
            print(f"  WARN: column {col} not in summary CSV")
            continue
        y = df[col].values
        ax.plot(eps, y, marker="o", color=SIZE_BIN_COLORS[bin_label],
                linewidth=2.0, label=bin_label)

    handles = ax.get_legend_handles_labels()[0] + extra_handles
    ax.legend(handles=handles, loc="upper left", fontsize=9, framealpha=0.95)
    ax.set_xlim(eps.min() - 0.3, eps.max() + 0.3)
    plt.tight_layout()
    out2 = os.path.join(FIG_DIR, "sq54_fig2_stratified_test_mae.png")
    plt.savefig(out2, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out2}")

    # ====================================================================
    # Figure 3: drift above init-noise floor with 95% CI
    # ====================================================================
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    extra_handles = setup_axes(
        ax, "MLP prediction drift attributable to training noise",
        "Drift above init-noise floor"
    )

    mean = df["drift_above_init"].values
    lo   = df["drift_above_init_lo"].values
    hi   = df["drift_above_init_hi"].values
    ax.fill_between(eps, lo, hi, alpha=0.2, color="#9467bd",
                    label=r"95% cluster-bootstrap CI")
    ax.plot(eps, mean, marker="o", color="#9467bd",
            linewidth=2.0, label="CV-averaged mean")
    ax.axhline(0, color="black", linewidth=0.7, alpha=0.5)

    # operating-point text annotations
    for label, mae in BLOK_OPERATING.items():
        y_at_mae = float(np.interp(mae, eps, mean))
        ax.annotate(f"+{y_at_mae:.3f} cm", xy=(mae, y_at_mae),
                    xytext=(mae + 0.5, y_at_mae - 0.02),
                    fontsize=9, color=BLOK_COLORS[label])

    handles = ax.get_legend_handles_labels()[0] + extra_handles
    ax.legend(handles=handles, loc="upper left", fontsize=9, framealpha=0.95)
    ax.set_xlim(eps.min() - 0.3, eps.max() + 0.3)
    plt.tight_layout()
    out3 = os.path.join(FIG_DIR, "sq54_fig3_drift_above_init.png")
    plt.savefig(out3, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out3}")

    print(f"\n=== Done. 3 figures in {FIG_DIR} ===")


if __name__ == "__main__":
    main()
