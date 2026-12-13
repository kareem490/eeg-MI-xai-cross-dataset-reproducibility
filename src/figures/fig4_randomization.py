"""Figure 4: cascading parameter randomization (learned-parameter dependence).

Spearman rho between the original map and the map after each randomization stage (classifier first, first temporal
convolution last), for signed and absolute maps. Lines: mean over the nine evaluation conditions of the primary
analysis (three within-domain references and six transfer pairs; randomization_trajectories.csv); bands: range over
the nine conditions.
"""

import matplotlib.pyplot as plt
import pandas as pd

from src import config as cfg
from src.figures.common import (EXPLAINER_COLORS, EXPLAINER_LABELS, EXPLAINERS, FULL_WIDTH, MODEL_LABELS, MODELS,
                                STATS, panel_label, save, setup_style)

STAGE_LABELS = {
    "original": "Original",
    "final_layer": "Classifier",
    "fc": "FC",
    "conv_separable_depth+conv_separable_point+bnorm_2": "Separable conv.",
    "conv_spatial+bnorm_1": "Spatial conv.",
    "conv_temporal+bnorm_temporal": "Temporal conv.",
    "conv_time_spat.conv_spat+bnorm": "Spatial conv.",
    "conv_time_spat.conv_time": "Temporal conv.",
    "patch_embedding.projection": "Projection",
    "patch_embedding.shallownet.1+patch_embedding.shallownet.2": "Spatial conv.",
    "patch_embedding.shallownet.0": "Temporal conv.",
}
for i in range(6):
    STAGE_LABELS[f"transformer.{i}"] = f"Transformer {i + 1}"
ROWS = {"rho_signed": "Signed maps", "rho_abs": "Absolute maps"}


def make():
    setup_style()
    t = pd.read_csv(STATS / "randomization_trajectories.csv")
    t = t[(t["analysis"] == cfg.PRIMARY_ANALYSIS) & t["explainer"].isin(EXPLAINERS)]
    assert t.groupby(["model", "explainer"])[["source", "target"]].apply(lambda g: len(g.drop_duplicates())).eq(9).all()
    widths = [t[t["model"] == m]["stage"].max() + 2 for m in MODELS]
    fig, axes = plt.subplots(2, 3, figsize=(FULL_WIDTH, 4.5), sharey="row", gridspec_kw={"width_ratios": widths})
    for c, model in enumerate(MODELS):
        tm = t[t["model"] == model]
        stages = tm[["stage", "stage_name"]].drop_duplicates().sort_values("stage")
        for r, col in enumerate(ROWS):
            ax = axes[r, c]
            for explainer in EXPLAINERS:
                g = tm[tm["explainer"] == explainer].groupby("stage")[col].agg(["mean", "min", "max"])
                color = EXPLAINER_COLORS[explainer]
                ax.fill_between(g.index, g["min"], g["max"], color=color, alpha=0.11, lw=0)
                ax.plot(g.index, g["mean"], color=color, marker="o", ms=2.6, lw=1.1, label=EXPLAINER_LABELS[explainer])
            ax.axhline(0, color="black", lw=0.5, ls=":")
            ax.set_ylim(min(-0.1, t[col].min() - 0.03), 1.04)
            ax.set_xlim(-0.4, stages["stage"].max() + 0.4)
            ax.set_xticks(stages["stage"])
            if r == 1:
                ax.set_xticklabels([STAGE_LABELS[s] for s in stages["stage_name"]], rotation=55, ha="right",
                                   rotation_mode="anchor", fontsize=6.3)
            else:
                ax.set_xticklabels([])
                ax.set_title(MODEL_LABELS[model])
            if c == 0:
                ax.set_ylabel(f"{ROWS[col]}\nSpearman ρ with the original map")
            ax.grid(axis="y", color="#eeeeee", lw=0.5)
            ax.set_axisbelow(True)
    fig.text(0.53, -0.035, "Randomization stage (cumulative, from the output layer to the input layer)", ha="center",
             fontsize=7.5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc="upper center", bbox_to_anchor=(0.53, 1.045))
    panel_label(axes[0, 0], "a", x=-0.32, y=1.03)
    panel_label(axes[1, 0], "b", x=-0.32, y=1.03)
    fig.tight_layout(h_pad=0.8, w_pad=0.6)
    save(fig, "Fig4_parameter_randomization")
