"""Figure 5: ERD reference and within-domain attribution maps.

(a) Channel layout with the sensorimotor ROIs, and the population ERD maps (mu + beta desynchronization strength,
    Eq. 4) of each dataset for left- and right-hand imagery (mean of the subject maps, results/erd).
(b) Population spatial attribution profiles within domain (population_maps.csv, primary analysis, mean of the three
    datasets), per architecture and explainer, with the mean N_ERD over subjects (subject_endpoints.csv).
(c) Population temporal attribution profiles within domain: the temporal profile of every subject and class
    (results/xai/jobs/primary, correctly classified trials, trained networks) normalized to unit sum, averaged over
    classes and replicates per subject and then over subjects.

Maps and profiles are shown relative to a flat map: 1 = the share of a flat map (1/21 per channel, 1/480 per sample).
ERD and attribution maps share one colour scale.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.gridspec import GridSpec

from src import config as cfg
from src.erd import erd_maps
from src.figures.common import (DATASET_LABELS, DATASETS, EXPLAINER_COLORS, EXPLAINER_LABELS, EXPLAINERS, FULL_WIDTH,
                                MODEL_LABELS, MODELS, STATS, channel_positions, check_against_paper, panel_label, save,
                                setup_style, topomap)

CHANNELS = cfg.HARMONIZED_CHANNELS
N_CH = len(CHANNELS)
ROI = cfg.ROI_LEFT_SENSORIMOTOR + cfg.ROI_RIGHT_SENSORIMOTOR
JOBS = cfg.RESULTS_DIR / "xai" / "jobs" / cfg.PRIMARY_ANALYSIS
CLASS_LABELS = {0: "Left hand", 1: "Right hand"}
CMAP = "RdBu_r"

# Share of the attribution mass in 0-0.5 s after the cue reported in the paper (%, mean of the four explainers).
EARLY_SHARE = {"eegnet": 23, "shallowfbcspnet": 14, "eegconformer": 14}


def erd_population():
    erd = erd_maps(pd.read_csv(cfg.RESULTS_DIR / "erd" / "erd_subject_class.csv"))
    return {(ds, cls): N_CH * np.mean([m for (d, _, c), m in erd.items() if d == ds and c == cls], axis=0)
            for ds in DATASETS for cls in CLASS_LABELS}


def attribution_population():
    maps = pd.read_csv(STATS / "population_maps.csv")
    maps = maps[(maps["analysis"] == cfg.PRIMARY_ANALYSIS) & (maps["domain"] == "Within")]
    assert maps.groupby(["model", "explainer"]).size().eq(len(DATASETS)).all()
    mean = maps.groupby(["model", "explainer"])[CHANNELS].mean()
    return N_CH * mean.div(mean.sum(axis=1), axis=0)


def n_erd():
    e = pd.read_csv(STATS / "subject_endpoints.csv")
    e = e[(e["analysis"] == cfg.PRIMARY_ANALYSIS) & (e["selection"] == "correct") & (e["domain"] == "Within")]
    return e.groupby(["model", "explainer"])["N_ERD"].mean()


def temporal_population() -> pd.Series:
    rows = []
    for job in sorted(JOBS.glob("Within_*")):
        index = pd.read_parquet(job / "maps.parquet")
        with np.load(job / "maps.npz") as z:
            temporal = z["temporal"]
        keep = (index["correct"] & (index["network"] == "trained")).to_numpy()
        share = temporal[keep] / temporal[keep].sum(axis=1, keepdims=True)
        index = index[keep].reset_index(drop=True)
        rows += [(r.model, r.explainer, r.target, r.subject, share[i]) for i, r in enumerate(index.itertuples())]
    d = pd.DataFrame(rows, columns=["model", "explainer", "target", "subject", "profile"])
    subject = d.groupby(["model", "explainer", "target", "subject"])["profile"].apply(lambda s: np.mean(np.stack(s), 0))
    return subject.groupby(["model", "explainer"]).apply(lambda s: cfg.N_TIMES * np.mean(np.stack(s), 0))


def layout(ax):
    """Enlarged schematic of the 21 channel positions used in every scalp map (nose up)."""
    pos = channel_positions()
    for (x, y), name in zip(pos, CHANNELS):
        color = "#D55E00" if name in ROI else "black"
        ax.scatter([x], [y], s=5, c=color, lw=0, zorder=5)
        ax.text(x, y - 0.0028, name, ha="center", va="top", fontsize=4.9, color=color,
                fontweight="bold" if name in ROI else "normal")
    ax.set_xlim(pos[:, 0].min() - 0.008, pos[:, 0].max() + 0.008)
    ax.set_ylim(pos[:, 1].min() - 0.012, pos[:, 1].max() + 0.005)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Channel layout\n(ROI in orange)", fontsize=6.8, fontweight="normal", pad=2)


def make():
    setup_style()
    erd = erd_population()
    attr = attribution_population()
    concordance = n_erd()
    temporal = temporal_population()
    vmax = max(max(m.max() for m in erd.values()), attr.to_numpy().max())
    vmax = np.ceil(vmax * 10) / 10
    norm = TwoSlopeNorm(vmin=0, vcenter=1, vmax=vmax)

    fig = plt.figure(figsize=(FULL_WIDTH, 6.4))
    outer = GridSpec(2, 1, height_ratios=[1.0, 3.25], hspace=0.14, figure=fig)
    top = outer[0].subgridspec(1, 8, width_ratios=[1.45, 0.12, 1, 1, 1, 1, 1, 1], wspace=0.05)
    ax_layout = fig.add_subplot(top[0])
    layout(ax_layout)
    im = None
    erd_axes = []
    for k, cls in enumerate(CLASS_LABELS):
        for j, ds in enumerate(DATASETS):
            ax = fig.add_subplot(top[2 + 3 * k + j])
            im = topomap(erd[(ds, cls)], ax, cmap=CMAP, cnorm=norm, contours=6)
            ax.set_title(DATASET_LABELS[ds], fontsize=6.8, fontweight="normal", pad=2)
            erd_axes.append(ax)
    for k, cls in enumerate(CLASS_LABELS):
        left, right = erd_axes[3 * k].get_position(), erd_axes[3 * k + 2].get_position()
        x0, x1 = left.x0 + 0.01, right.x1 - 0.01
        y = left.y1 + 0.033
        fig.add_artist(plt.Line2D([x0, x1], [y, y], color="black", lw=0.6, transform=fig.transFigure))
        fig.text((x0 + x1) / 2, y + 0.006, f"ERD, {CLASS_LABELS[cls].lower()} imagery", ha="center", va="bottom",
                 fontsize=7.5, fontweight="bold")

    bottom = outer[1].subgridspec(3, 6, width_ratios=[1, 1, 1, 1, 0.42, 2.55], hspace=0.42, wspace=0.06)
    time = np.arange(cfg.N_TIMES) / cfg.SAMPLING_RATE
    for r, model in enumerate(MODELS):
        for c, explainer in enumerate(EXPLAINERS):
            ax = fig.add_subplot(bottom[r, c])
            topomap(attr.loc[(model, explainer)].to_numpy(), ax, cmap=CMAP, cnorm=norm, contours=6)
            ax.text(0.5, -0.04, f"$N_{{ERD}}$ = {concordance.loc[(model, explainer)]:.2f}".replace("-", "−"),
                    transform=ax.transAxes, ha="center", va="top", fontsize=6.5)
            if r == 0:
                title = {"gradient_input": "Gradient\n× Input", "integrated_gradients": "Integrated\nGradients"}
                ax.set_title(title.get(explainer, EXPLAINER_LABELS[explainer]), fontsize=7, pad=3, va="bottom")
            if c == 0:
                ax.text(-0.13, 0.5, MODEL_LABELS[model], transform=ax.transAxes, rotation=90, ha="center",
                        va="center", fontsize=7.5, fontweight="bold")
            if r == 0 and c == 0:
                ax_b = ax
        ax = fig.add_subplot(bottom[r, 5])
        ax.axvspan(0, 0.5, color="#eeeeee", lw=0, zorder=0)
        ax.axhline(1, color="black", lw=0.6, ls=":", zorder=1)
        for explainer in EXPLAINERS:
            ax.plot(time, temporal[(model, explainer)], color=EXPLAINER_COLORS[explainer], lw=0.9,
                    label=EXPLAINER_LABELS[explainer], zorder=3)
        early = np.mean([temporal[(model, e)][:int(0.5 * cfg.SAMPLING_RATE)].sum() / cfg.N_TIMES for e in EXPLAINERS])
        check_against_paper(f"0-0.5 s share of {MODEL_LABELS[model]} (%)", 100 * early, EARLY_SHARE[model], 0)
        ax.text(0.0, 1.02, f"0–0.5 s: {100 * early:.0f}% of the mass", transform=ax.get_xaxis_transform(),
                ha="left", va="bottom", fontsize=6, color="#444444")
        ax.set_xlim(0, 3)
        ax.set_ylim(0, 2.5)
        if r == 1:
            ax.set_ylabel("Attribution mass relative to a flat profile")
        ax.set_title(MODEL_LABELS[model], fontsize=7, fontweight="normal", pad=2, loc="right")
        if r < 2:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("Time from cue (s)")
        if r == 0:
            ax_c = ax
            ax.legend(loc="upper right", handlelength=1.4, fontsize=6.2, labelspacing=0.3)

    cax = fig.add_axes([0.915, erd_axes[-1].get_position().y0 + 0.012, 0.012, erd_axes[-1].get_position().height - 0.024])
    cb = fig.colorbar(im, cax=cax, ticks=[0, 0.5, 1, 1.5, 2])
    cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(labelsize=6)
    cb.set_label("Relative to flat map", fontsize=6.5)
    panel_label(ax_layout, "a", x=-0.05, y=1.12)
    panel_label(ax_b, "b", x=-0.2, y=1.12)
    panel_label(ax_c, "c", x=-0.2, y=1.12)
    save(fig, "Fig5_erd_concordance")
