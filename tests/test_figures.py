import warnings

import numpy as np
import pytest
from PIL import Image

from src import config as cfg
from src.figures import common


def test_save_writes_600_dpi_png_and_pdf(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "FIGURES_DIR", tmp_path)
    common.setup_style()
    fig, ax = common.plt.subplots(figsize=(1.0, 1.0))
    ax.plot([0, 1], [0, 1])
    common.save(fig, "check")
    with Image.open(tmp_path / "check.png") as im:
        assert np.allclose(im.info["dpi"], (600, 600), atol=0.5)
        assert im.width > 500
    assert (tmp_path / "check.pdf").read_bytes().startswith(b"%PDF")


def test_check_against_paper_warns_only_on_a_different_rounded_value():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        common.check_against_paper("score", 0.0804, 0.080, 3)
        common.check_against_paper("share", 23.4, 23, 0)
    with pytest.warns(UserWarning, match="the paper reports 0.08"):
        common.check_against_paper("score", 0.0816, 0.080, 3)
