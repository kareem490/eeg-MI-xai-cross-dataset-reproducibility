"""Figure 3: faithfulness score F2 within domain and after transfer (H2).

One value per subject: the subject endpoint (primary analysis, correctly classified trials) averaged over the three
architectures and, after transfer, over the two source datasets. This is the aggregation of Table 4 of the paper.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config as cfg
from src.figures.common import (DOMAIN_COLORS, DOMAIN_LABELS, EXPLAINER_LABELS, EXPLAINERS, FULL_WIDTH, STATS,
                                check_against_paper, panel_label, save, setup_style, subject_uid)

ORDER = EXPLAINERS + [cfg.RANDOM_EXPLAINER]
DOMAINS = ["Within", "Transfer"]
OPERATORS = {"P1": "P1, temporal interpolation", "P2": "P2, source-spectrum noise"}

# Means and SDs of Table 4 of the paper.
TABLE4 = {("Within", "gradient_input", "F2_P1"): (0.080, 0.035), ("Transfer", "saliency", "F2_P2"): (0.055, 0.009),
          ("Transfer", "integrated_gradients", "F2_P1"): (0.085, 0.019)}


def load() -> pd.DataFrame:
    e = pd.read_csv(STATS / "subject_endpoints.csv")
    e = e[(e["analysis"] == cfg.PRIMARY_ANALYSIS) & (e["selection"] == "correct")].copy()
    e["uid"] = subject_uid(e)
    s = e.groupby(["domain", "explainer", "uid"])[["F2_P1", "F2_P2"]].mean().reset_index()
    for (domain, explainer, col), (mean, sd) in TABLE4.items():
        v = s[(s["domain"] == domain) & (s["explainer"] == explainer)][col]
        check_against_paper(f"{col} mean, {domain}, {explainer}", v.mean(), mean, 3)
        check_against_paper(f"{col} SD, {domain}, {explainer}", v.std(), sd, 3)
    return s


def panel(ax, s, op):
    col = f"F2_{op}"
    rng = np.random.default_rng(1)
    width = 0.36
    for i, explainer in enumerate(ORDER):
        for k, domain in enumerate(DOMAINS):
            x = i + (k - 0.5) * (width + 0.04)
            v = s[(s["domain"] == domain) & (s["explainer"] == explainer)][col].to_numpy()
            color = DOMAIN_COLORS[domain]
            ax.boxplot(v, positions=[x], widths=width, showfliers=False, patch_artist=True,
                       medianprops=dict(color="black", lw=0.9), whiskerprops=dict(color=color, lw=0.7),
                       capprops=dict(color=color, lw=0.7), boxprops=dict(facecolor=color, alpha=0.25, ec=color, lw=0.7),
                       zorder=2)
            ax.scatter(x + rng.uniform(-width * 0.32, width * 0.32, len(v)), v, s=1.6, color=color, alpha=0.5, lw=0,
                       zorder=3)
            ax.plot([x - width / 2, x + width / 2], [v.mean()] * 2, color="white", lw=0, zorder=4)
            ax.scatter([x], [v.mean()], marker="D", s=9, color="white", ec="black", lw=0.6, zorder=5)
    ax.axhline(0, color="black", lw=0.6, zorder=1)
    ax.axvline(len(EXPLAINERS) - 0.5, color="#bbbbbb", lw=0.6, ls=":")
    ax.set_xticks(range(len(ORDER)), [EXPLAINER_LABELS[e].replace("Integrated Gradients", "Integrated\nGradients")
                                      .replace("Gradient × Input", "Gradient\n× Input") for e in ORDER])
    ax.set_xlim(-0.6, len(ORDER) - 0.4)
    ax.set_title(f"Operator {OPERATORS[op]}", fontweight="bold")
    ax.set_ylabel(r"$F_2 = \mathrm{AUC_{LeRF}} - \mathrm{AUC_{MoRF}}$" + "\n(subject mean)")


def make():
    setup_style()
    s = load()
    fig, axes = plt.subplots(1, 2, figsize=(FULL_WIDTH, 2.9), sharey=True)
    for ax, op in zip(axes, OPERATORS):
        panel(ax, s, op)
    axes[1].set_ylabel("")
    axes[1].tick_params(labelleft=True)
    lo = min(s["F2_P1"].min(), s["F2_P2"].min())
    hi = max(s["F2_P1"].max(), s["F2_P2"].max())
    axes[0].set_ylim(lo - 0.01, hi + 0.01)
    handles = [plt.Rectangle((0, 0), 1, 1, fc=DOMAIN_COLORS[d], alpha=0.45, ec=DOMAIN_COLORS[d]) for d in DOMAINS]
    handles.append(plt.Line2D([], [], marker="D", ls="", ms=3.5, mfc="white", mec="black", mew=0.6))
    fig.legend(handles, [DOMAIN_LABELS[d] for d in DOMAINS] + ["Mean"], ncol=3, loc="upper center",
               bbox_to_anchor=(0.5, 1.06))
    for ax, letter in zip(axes, "ab"):
        panel_label(ax, letter, x=-0.1 if letter == "a" else -0.06, y=1.02)
    fig.tight_layout(w_pad=1.5)
    save(fig, "Fig3_faithfulness_F2")
