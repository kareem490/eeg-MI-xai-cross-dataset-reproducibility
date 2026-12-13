"""Figure 2: zero-shot versus LOSO balanced accuracy of the same target subjects (H1).

(a) Balanced accuracy per architecture; the diagonal holds the LOSO accuracy of each dataset and the off-diagonal
    cells the zero-shot accuracy (mean over subjects of the replicate-averaged accuracy, primary analysis).
(b) Per-subject difference zero-shot minus LOSO for the 18 transfer conditions, with the Holm-corrected paired
    Wilcoxon tests of h1_condition_contrasts.csv and the mixed-model estimate of h1_mixed_model.csv.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec

from src import config as cfg
from src.figures.common import (DATASET_LABELS, DATASETS, FULL_WIDTH, MODEL_COLORS, MODEL_LABELS, MODELS, STATS,
                                check_against_paper, panel_label, save, setup_style)


def load():
    loso = pd.read_csv(cfg.RESULTS_DIR / "loso" / "loso_subject_metrics.csv")
    loso = loso.rename(columns={"dataset": "target", "balanced_accuracy": "loso"})
    zs = pd.read_csv(cfg.RESULTS_DIR / "transfer" / "subject_metrics.csv")
    zs = zs[(zs["analysis"] == cfg.PRIMARY_ANALYSIS) & (zs["domain"] == "Transfer")]
    d = zs.merge(loso[["target", "model", "subject", "loso"]], on=["target", "model", "subject"], validate="m:1")
    d["difference"] = 100 * (d["balanced_accuracy"] - d["loso"])
    contrasts = pd.read_csv(STATS / "h1_condition_contrasts.csv")
    check = d.groupby(["source", "target", "model"])["difference"].median().reset_index()
    check = check.merge(contrasts, on=["source", "target", "model"])
    assert np.allclose(check["difference"], 100 * check["median_difference"], atol=1e-6)
    summary = pd.read_csv(cfg.RESULTS_DIR / "loso" / "loso_summary.csv")
    return d, contrasts, summary


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


def matrices(fig, gs, contrasts, summary):
    cmap = LinearSegmentedColormap.from_list("acc", ["#f7fbff", "#c6dbef", "#6baed6", "#2171b5", "#08306b"])
    vmin, vmax = 50, 80
    axes = []
    for c, model in enumerate(MODELS):
        ax = fig.add_subplot(gs[c])
        mat = np.full((3, 3), np.nan)
        for i, s in enumerate(DATASETS):
            for j, t in enumerate(DATASETS):
                if s == t:
                    row = summary[(summary["dataset"] == t) & (summary["model"] == model)]
                    mat[i, j] = 100 * row["balanced_accuracy"].iloc[0]
                else:
                    row = contrasts[(contrasts["source"] == s) & (contrasts["target"] == t) & (contrasts["model"] == model)]
                    mat[i, j] = 100 * row["bacc_zero_shot"].iloc[0]
        im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax)
        for i in range(3):
            for j in range(3):
                v = mat[i, j]
                color = "white" if (v - vmin) / (vmax - vmin) > 0.55 else "black"
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7.5, color=color,
                        fontweight="bold" if i == j else "normal")
                if i == j:
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="black", lw=1.0))
                    ax.text(j, i + 0.3, "LOSO", ha="center", va="center", fontsize=5.5, color=color)
        labels = [DATASET_LABELS[d] for d in DATASETS]
        ax.set_xticks(range(3), labels)
        ax.set_yticks(range(3), labels if c == 0 else [])
        ax.tick_params(length=0)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_xticks(np.arange(-0.5, 3), minor=True)
        ax.set_yticks(np.arange(-0.5, 3), minor=True)
        ax.grid(which="minor", color="white", lw=1.2)
        ax.tick_params(which="minor", length=0)
        ax.set_title(MODEL_LABELS[model], color=MODEL_COLORS[model])
        ax.set_xlabel("Target dataset")
        if c == 0:
            ax.set_ylabel("Source dataset")
        axes.append(ax)
    return axes, im


def differences(ax, d, contrasts, beta):
    pairs = [(s, t) for s in DATASETS for t in DATASETS if s != t]
    width = 0.26
    rng = np.random.default_rng(0)
    for p, (s, t) in enumerate(pairs):
        for m, model in enumerate(MODELS):
            x = p + (m - 1) * width
            v = d[(d["source"] == s) & (d["target"] == t) & (d["model"] == model)]["difference"].to_numpy()
            color = MODEL_COLORS[model]
            ax.boxplot(v, positions=[x], widths=width * 0.78, showfliers=False, patch_artist=True,
                       medianprops=dict(color="black", lw=0.9), whiskerprops=dict(color=color, lw=0.7),
                       capprops=dict(color=color, lw=0.7), boxprops=dict(facecolor=color, alpha=0.28, ec=color, lw=0.7))
            jitter = rng.uniform(-width * 0.28, width * 0.28, size=len(v))
            ax.scatter(x + jitter, v, s=2.2 if len(v) > 20 else 5, color=color, alpha=0.55, lw=0, zorder=3)
            row = contrasts[(contrasts["source"] == s) & (contrasts["target"] == t) & (contrasts["model"] == model)]
            p_holm = row["p_holm"].iloc[0]
            ax.text(x, 33, stars(p_holm), ha="center", va="bottom", fontsize=6.5 if p_holm < 0.05 else 5.5,
                    color="black" if p_holm < 0.05 else "#666666")
        if p:
            ax.axvline(p - 0.5, color="#dddddd", lw=0.6, zorder=0)
    ax.axhline(0, color="black", lw=0.6)
    est, lo, hi = 100 * beta["estimate"], 100 * beta["ci_lower"], 100 * beta["ci_upper"]
    ax.axhspan(lo, hi, color="#999999", alpha=0.25, lw=0, zorder=0)
    ax.axhline(est, color="#555555", lw=0.8, ls="--", zorder=1)
    est, lo, hi = (f"{v:.1f}".replace("-", "−") for v in (est, lo, hi))
    ax.text(len(pairs) - 0.55, -47, f"Dashed line: mixed-model estimate {est} points [{lo}, {hi}]", ha="right",
            va="center", fontsize=6.5, color="#333333")
    labels = [f"{DATASET_LABELS[s]}\n→ {DATASET_LABELS[t]}" for s, t in pairs]
    ax.set_xticks(range(len(pairs)), labels)
    ax.set_xlim(-0.5, len(pairs) - 0.5)
    ax.set_ylim(-52, 42)
    ax.set_ylabel("Zero-shot − LOSO balanced accuracy\n(percentage points, per subject)")
    handles = [plt.Rectangle((0, 0), 1, 1, fc=MODEL_COLORS[m], alpha=0.5, ec=MODEL_COLORS[m]) for m in MODELS]
    ax.legend(handles, [MODEL_LABELS[m] for m in MODELS], ncol=3, loc="center left", bbox_to_anchor=(0.0, 0.055),
              handlelength=1.2, columnspacing=1.2)


def make():
    setup_style()
    d, contrasts, summary = load()
    mm = pd.read_csv(STATS / "h1_mixed_model.csv")
    beta = mm.set_index("term").loc["transfer"]
    check_against_paper("H1 mixed-model transfer effect (points)", 100 * beta["estimate"], -9.7, 1)
    fig = plt.figure(figsize=(FULL_WIDTH, 5.3))
    outer = GridSpec(2, 1, height_ratios=[1.0, 1.3], hspace=0.38, figure=fig)
    top = outer[0].subgridspec(1, 4, width_ratios=[1, 1, 1, 0.06], wspace=0.12)
    axes, im = matrices(fig, [top[0], top[1], top[2]], contrasts, summary)
    cax = fig.add_subplot(top[3])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Balanced accuracy (%)")
    cb.outline.set_linewidth(0.5)
    ax = fig.add_subplot(outer[1])
    differences(ax, d, contrasts, beta)
    panel_label(axes[0], "a", x=-0.42, y=1.05)
    panel_label(ax, "b", x=-0.075, y=1.02)
    save(fig, "Fig2_accuracy_H1")
