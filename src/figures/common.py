"""Shared style, labels, colours, saving and scalp maps of the paper figures.

Every figure reads the frozen results of steps 0-5; nothing is trained, explained or tested again. Figures are drawn
at the double-column width (180 mm) and saved to the figures directory as a 600 dpi PNG and a vector PDF.
"""

import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mne  # noqa: E402
import numpy as np  # noqa: E402

from src import config as cfg  # noqa: E402

STATS = cfg.RESULTS_DIR / "statistics"
DPI = 600
FULL_WIDTH = 7.09  # inches, 180 mm

DATASET_LABELS = {"BCI2a": "BCI IV-2a", "OpenBMI": "OpenBMI", "Physionet": "PhysioNet"}
MODEL_LABELS = {"eegnet": "EEGNet", "shallowfbcspnet": "ShallowFBCSPNet", "eegconformer": "EEGConformer"}
EXPLAINER_LABELS = {"saliency": "Saliency", "smoothgrad": "SmoothGrad", "gradient_input": "Gradient × Input",
                    "integrated_gradients": "Integrated Gradients", "random": "Random"}

# Gradient-only explainers first, then the two that multiply the gradient by the input.
EXPLAINERS = ["saliency", "smoothgrad", "gradient_input", "integrated_gradients"]
MODELS = cfg.MODELS
DATASETS = cfg.DATASETS

# Colour-blind-safe palettes (Okabe-Ito and Tol).
EXPLAINER_COLORS = {"saliency": "#0072B2", "smoothgrad": "#56B4E9", "gradient_input": "#D55E00",
                    "integrated_gradients": "#E69F00", "random": "#8C8C8C"}
MODEL_COLORS = {"eegnet": "#332288", "shallowfbcspnet": "#117733", "eegconformer": "#AA4499"}
DOMAIN_COLORS = {"Within": "#4477AA", "Transfer": "#EE6677"}
DOMAIN_LABELS = {"Within": "Within domain", "Transfer": "After transfer"}


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "font.size": 7.5,
        "axes.labelsize": 7.5,
        "axes.titlesize": 8,
        "axes.titleweight": "bold",
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "legend.frameon": False,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "lines.linewidth": 1.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.dpi": 150,
        "savefig.dpi": DPI,
    })


def save(fig: plt.Figure, name: str) -> None:
    """Writes the figure as a 600 dpi PNG and a vector PDF (scalp-map images inside the PDF at 600 dpi)."""
    cfg.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    kwargs = dict(bbox_inches="tight", pad_inches=0.03, facecolor="white")
    fig.savefig(cfg.FIGURES_DIR / f"{name}.png", dpi=DPI, **kwargs)
    fig.savefig(cfg.FIGURES_DIR / f"{name}.pdf", metadata={"CreationDate": None}, **kwargs)
    plt.close(fig)
    print(f"Saved {cfg.FIGURES_DIR / name}.png/.pdf")


def check_against_paper(name: str, value: float, reported: float, decimals: int) -> None:
    """Warns when a frozen result no longer rounds to the value reported in the paper."""
    if round(float(value), decimals) != reported:
        warnings.warn(f"{name} is {value:.{decimals + 1}f}; the paper reports {reported}.", stacklevel=2)


def panel_label(ax: plt.Axes, letter: str, x: float = -0.02, y: float = 1.0) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", ha="right", va="bottom")


def subject_uid(df):
    return df["target"] + "_" + df["subject"].astype(str)


def montage_info() -> mne.Info:
    info = mne.create_info(cfg.HARMONIZED_CHANNELS, sfreq=cfg.SAMPLING_RATE, ch_types="eeg")
    info.set_montage(mne.channels.make_standard_montage("standard_1005"))
    return info


def channel_positions() -> np.ndarray:
    """2-D positions of the channels in the coordinates of mne.viz.plot_topomap (default head sphere)."""
    from mne.channels.layout import _find_topomap_coords
    return _find_topomap_coords(montage_info(), picks="eeg")


def topomap(values, ax: plt.Axes, cmap="RdBu_r", cnorm=None, vlim=(None, None), contours=6, names=False,
            mask=None, sensor_size=1.2):
    """Scalp map interpolated over the whole head (extrapolate='head'), as in MNE's default head view."""
    im, cn = mne.viz.plot_topomap(
        np.asarray(values, dtype=float), montage_info(), axes=ax, show=False, cmap=cmap, cnorm=cnorm,
        vlim=vlim if cnorm is None else (None, None), contours=contours, sensors=False,
        names=cfg.HARMONIZED_CHANNELS if names else None, mask=mask,
        mask_params=dict(marker="o", markerfacecolor="white", markeredgecolor="black", linewidth=0, markersize=3.2),
        extrapolate="head", image_interp="cubic", res=600, outlines="head", border="mean")
    if not names:
        pos = channel_positions()
        ax.scatter(pos[:, 0], pos[:, 1], s=sensor_size, c="black", lw=0, zorder=5)
    if cn is not None:
        for collection in cn.collections if hasattr(cn, "collections") else [cn]:
            collection.set_linewidth(0.35)
    for line in ax.lines:
        line.set_linewidth(0.7)
    return im
