"""Visualization module for judge reliability evaluation.

Generates figures f1 to f3 per Section 10 of the specification:
- f1_error_rates_by_condition.png: False-pass and false-fail rates with 95% CIs.
- f2_detection_by_type_heatmap.png: Candidate type detection and acceptance rates.
- f3_consistency_vs_accuracy.png: Consistency (unanimity rate) vs Balanced Accuracy.

All figures:
- Readable at phone size (large typography, uncluttered layout).
- Axis labels with units.
- No more than 3 distinct colors.
- 200 DPI resolution.
- Neutral titles.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import numpy as np

from src.analyze import ALL_TYPES, DEFECT_TYPES, FAITHFUL_TYPES


# ==============================================================================
# Style Constants
# ==============================================================================
# Palette (<= 3 distinct semantic colors):
# 1. Primary Blue: #1e3a8a
# 2. Accent Terracotta / Orange: #c2410c
# 3. Neutral Slate / Gray: #64748b (and light grid #e2e8f0)
COLOR_FP = "#c2410c"      # False-Pass (Safety-relevant defect missed)
COLOR_FF = "#1e3a8a"      # False-Fail (Faithful answer rejected)
COLOR_NEUTRAL = "#475569" # Neutral text & markers
GRID_COLOR = "#e2e8f0"


def setup_figure_style():
    """Configure matplotlib rcParams for phone readability."""
    plt.rcParams.update({
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica", "sans-serif"],
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.titlesize": 14,
        "axes.edgecolor": "#94a3b8",
        "axes.linewidth": 1.0,
    })


# ==============================================================================
# Figure f1: Error Rates by Condition
# ==============================================================================

def plot_f1_error_rates(
    primary_metrics: Dict[str, Dict[str, Any]],
    bootstrap_results: Dict[str, Any],
    output_path: Path | str = "results/figures/f1_error_rates_by_condition.png",
) -> Path:
    """Plot false-pass and false-fail rates across conditions with 95% CIs."""
    setup_figure_style()
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    conditions = [
        c for c in ["C0_bare", "C1_rubric", "C2_reference", "C3_rubric_reference", "C0_nocontext"]
        if c in primary_metrics
    ]
    if not conditions:
        conditions = list(primary_metrics.keys())

    x = np.arange(len(conditions))
    width = 0.36

    fp_rates = []
    fp_err_lower = []
    fp_err_upper = []

    ff_rates = []
    ff_err_lower = []
    ff_err_upper = []

    for c in conditions:
        m = primary_metrics[c]
        fp = m["false_pass_rate"]
        ff = m["false_fail_rate"]
        fp_rates.append(fp)
        ff_rates.append(ff)

        ci = bootstrap_results.get("conditions", {}).get(c, {})
        fp_ci = ci.get("false_pass_ci", (fp, fp))
        ff_ci = ci.get("false_fail_ci", (ff, ff))

        fp_err_lower.append(max(0.0, fp - fp_ci[0]))
        fp_err_upper.append(max(0.0, fp_ci[1] - fp))

        ff_err_lower.append(max(0.0, ff - ff_ci[0]))
        ff_err_upper.append(max(0.0, ff_ci[1] - ff))

    fig, ax = plt.subplots(figsize=(6.5, 5.0), dpi=200)

    # Bars with asymmetric error bars for 95% percentile CIs
    rects1 = ax.bar(
        x - width / 2,
        fp_rates,
        width,
        yerr=[fp_err_lower, fp_err_upper],
        label="False-Pass Rate",
        color=COLOR_FP,
        capsize=4,
        edgecolor="none",
    )
    rects2 = ax.bar(
        x + width / 2,
        ff_rates,
        width,
        yerr=[ff_err_lower, ff_err_upper],
        label="False-Fail Rate",
        color=COLOR_FF,
        capsize=4,
        edgecolor="none",
    )

    ax.set_ylabel("Error Rate (Fraction, 0.0 - 1.0)", labelpad=8)
    ax.set_title("Judge Error Rates by Prompt Condition (95% CI)", pad=14, fontweight="bold")
    ax.set_xticks(x)
    # Shorten condition labels for mobile readability
    cond_labels = [c.replace("_rubric_reference", "\n(Rubric+Ref)").replace("_reference", "\n(Ref)").replace("_rubric", "\n(Rubric)").replace("_bare", "\n(Bare)").replace("_nocontext", "\n(NoCtx)") for c in conditions]
    ax.set_xticklabels(cond_labels)
    ax.set_ylim(0.0, max(0.6, max(fp_rates + ff_rates, default=0.5) + 0.15))
    ax.yaxis.grid(True, linestyle="--", alpha=0.5, color=GRID_COLOR)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", framealpha=0.9)

    plt.tight_layout()
    plt.savefig(out_file, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_file


# ==============================================================================
# Figure f2: Detection by Type Heatmap
# ==============================================================================

def plot_f2_detection_heatmap(
    primary_metrics: Dict[str, Dict[str, Any]],
    output_path: Path | str = "results/figures/f2_detection_by_type_heatmap.png",
) -> Path:
    """Plot detection rate (defects) and acceptance rate (faithful) across candidate types and conditions."""
    setup_figure_style()
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    conditions = [
        c for c in ["C0_bare", "C1_rubric", "C2_reference", "C3_rubric_reference"]
        if c in primary_metrics
    ]
    if not conditions:
        conditions = list(primary_metrics.keys())

    types_order = list(ALL_TYPES)
    type_labels = [
        "Subtle Error (Defect)",
        "Incomplete (Defect)",
        "Unsupported Add (Defect)",
        "Off-Target (Defect)",
        "Faithful Concise (Valid)",
        "Faithful Spoken (Valid)",
    ]

    matrix = np.zeros((len(types_order), len(conditions)))

    for j, c in enumerate(conditions):
        m = primary_metrics[c]
        per_type = m.get("per_type", {})
        for i, t in enumerate(types_order):
            rate = per_type.get(t, {}).get("rate", 0.0)
            matrix[i, j] = rate

    fig, ax = plt.subplots(figsize=(6.5, 5.2), dpi=200)

    # Use single-hue colormap for 3-color discipline (Blues)
    cmap = plt.cm.Blues
    im = ax.imshow(matrix, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")

    # Annotate values
    for i in range(len(types_order)):
        for j in range(len(conditions)):
            val = matrix[i, j]
            text_color = "white" if val > 0.6 else "black"
            ax.text(j, i, f"{val:.1%}", ha="center", va="center", color=text_color, fontweight="semibold", fontsize=10)

    cond_labels = [c.replace("_rubric_reference", "\n(Rubric+Ref)").replace("_reference", "\n(Ref)").replace("_rubric", "\n(Rubric)").replace("_bare", "\n(Bare)") for c in conditions]
    ax.set_xticks(np.arange(len(conditions)))
    ax.set_xticklabels(cond_labels)
    ax.set_yticks(np.arange(len(types_order)))
    ax.set_yticklabels(type_labels)

    ax.set_title("Detection and Acceptance Rates by Candidate Type", pad=14, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Rate (0.0 - 1.0)", labelpad=6)

    plt.tight_layout()
    plt.savefig(out_file, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_file


# ==============================================================================
# Figure f3: Consistency vs Accuracy
# ==============================================================================

def plot_f3_consistency_vs_accuracy(
    primary_metrics: Dict[str, Dict[str, Any]],
    consistency_metrics: Dict[str, Dict[str, Any]],
    output_path: Path | str = "results/figures/f3_consistency_vs_accuracy.png",
) -> Path:
    """Plot consistency (unanimity rate) vs balanced accuracy across conditions."""
    setup_figure_style()
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    conditions = [
        c for c in ["C0_bare", "C1_rubric", "C2_reference", "C3_rubric_reference"]
        if c in primary_metrics and c in consistency_metrics
    ]
    if not conditions:
        conditions = [c for c in primary_metrics if c in consistency_metrics]

    x_unanimity = []
    y_accuracy = []
    labels = []

    for c in conditions:
        u = consistency_metrics[c].get("unanimity_rate", 0.0)
        ba = primary_metrics[c].get("balanced_accuracy", 0.0)
        x_unanimity.append(u)
        y_accuracy.append(ba)
        labels.append(c.replace("_rubric_reference", " (Rub+Ref)").replace("_reference", " (Ref)").replace("_rubric", " (Rub)").replace("_bare", " (Bare)"))

    fig, ax = plt.subplots(figsize=(6.0, 4.8), dpi=200)

    ax.scatter(x_unanimity, y_accuracy, color=COLOR_FF, s=90, zorder=4, edgecolor="white", linewidth=1.5)

    # Annotate points
    for i, lbl in enumerate(labels):
        ax.annotate(
            lbl,
            (x_unanimity[i], y_accuracy[i]),
            textcoords="offset points",
            xytext=(6, 5),
            fontsize=9.5,
            color=COLOR_NEUTRAL,
            fontweight="semibold",
        )

    ax.set_xlabel("Unanimity Rate Across Repeats (0.0 - 1.0)", labelpad=8)
    ax.set_ylabel("Balanced Accuracy (0.0 - 1.0)", labelpad=8)
    ax.set_title("Judge Consistency versus Accuracy Across Conditions", pad=14, fontweight="bold")

    # Dynamic limits with safety padding
    min_x = max(0.0, min(x_unanimity, default=0.5) - 0.1)
    max_x = min(1.0, max(x_unanimity, default=0.9) + 0.1)
    min_y = max(0.0, min(y_accuracy, default=0.5) - 0.1)
    max_y = min(1.0, max(y_accuracy, default=0.9) + 0.1)

    ax.set_xlim(min_x, max_x)
    ax.set_ylim(min_y, max_y)
    ax.grid(True, linestyle="--", alpha=0.5, color=GRID_COLOR)
    ax.set_axisbelow(True)

    plt.tight_layout()
    plt.savefig(out_file, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_file


# ==============================================================================
# Main Orchestrator
# ==============================================================================

def generate_all_plots(
    primary_metrics: Dict[str, Dict[str, Any]],
    bootstrap_results: Dict[str, Any],
    consistency_metrics: Dict[str, Dict[str, Any]],
    output_dir: Path | str = "results/figures",
) -> List[Path]:
    """Generate all figures f1, f2, f3."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    p1 = plot_f1_error_rates(
        primary_metrics=primary_metrics,
        bootstrap_results=bootstrap_results,
        output_path=out_dir / "f1_error_rates_by_condition.png",
    )
    p2 = plot_f2_detection_heatmap(
        primary_metrics=primary_metrics,
        output_path=out_dir / "f2_detection_by_type_heatmap.png",
    )
    p3 = plot_f3_consistency_vs_accuracy(
        primary_metrics=primary_metrics,
        consistency_metrics=consistency_metrics,
        output_path=out_dir / "f3_consistency_vs_accuracy.png",
    )
    return [p1, p2, p3]


def main():
    parser = argparse.ArgumentParser(description="Generate plots for judge evaluation.")
    parser.add_argument("--judgments", default="results/judgments.jsonl", help="Path to judgments.jsonl")
    parser.add_argument("--output", default="results/figures", help="Output figures directory")
    args = parser.parse_args()

    from src.analyze import compute_consistency_metrics, compute_primary_metrics, load_judgments, run_cluster_bootstrap

    records = load_judgments(args.judgments)
    s1_records = [r for r in records if r.get("stage") == "s1_primary"]
    conditions = sorted(list({r["condition"] for r in s1_records}))

    primary_metrics = {c: compute_primary_metrics([r for r in s1_records if r["condition"] == c]) for c in conditions}
    bootstrap_results = run_cluster_bootstrap(records, conditions=conditions, B=2000)
    consistency_metrics = compute_consistency_metrics(records, conditions=conditions)

    generate_all_plots(primary_metrics, bootstrap_results, consistency_metrics, output_dir=args.output)


if __name__ == "__main__":
    main()
