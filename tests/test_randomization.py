import numpy as np
import pytest
import torch

from src import config as cfg
from src.models import get_model
from src.randomization import CASCADE_STAGES, batched_spearman, cascading_randomization, reinitialize
from src.xai import compute_attributions, compute_attributions_with_checks


@pytest.mark.parametrize("architecture", cfg.MODELS)
def test_stages_cover_every_parameter(architecture):
    model = get_model(architecture)
    modules = dict(model.named_modules())
    covered = set()
    for stage in CASCADE_STAGES[architecture]:
        for name in stage:
            assert name in modules, f"{name} missing from {architecture}"
            covered |= {id(p) for p in modules[name].parameters()}
    assert covered == {id(p) for p in model.parameters()}


@pytest.mark.parametrize("architecture", cfg.MODELS)
def test_reinitialize_changes_all_weights(architecture):
    model = get_model(architecture)
    for p in model.parameters():
        p.data.fill_(0.123)
    for stage in CASCADE_STAGES[architecture]:
        for name in stage:
            reinitialize(dict(model.named_modules())[name])
    for name, p in model.named_parameters():
        assert not torch.all(p == 0.123), name


def test_cascade_records_and_spearman():
    a = torch.randn(4, 50)
    np.testing.assert_allclose(batched_spearman(a, a), 1.0)
    np.testing.assert_allclose(batched_spearman(a, -a), -1.0)
    model = get_model("eegnet").eval()
    x = torch.randn(2, cfg.N_CHANNELS, cfg.N_TIMES)
    t = torch.tensor([0, 1])

    def explain(m, xb, tb, e):
        return compute_attributions(m, xb, tb, e, generator=torch.Generator().manual_seed(0)), {}

    records, randomized = cascading_randomization(model, "eegnet", x, t, explain, ["saliency", "smoothgrad"], seed=0)
    n_stages = len(CASCADE_STAGES["eegnet"]) + 1
    assert len(records) == 2 * 2 * n_stages
    assert all(r["rho_signed"] == 1.0 for r in records if r["stage"] == 0)
    assert any(not torch.equal(p, q) for p, q in zip(model.parameters(), randomized.parameters()))


def test_cascade_keeps_integrated_gradients_checks():
    model = get_model("shallowfbcspnet").eval()
    x = torch.randn(2, cfg.N_CHANNELS, cfg.N_TIMES)
    t = torch.tensor([0, 1])

    def explain(m, xb, tb, e):
        return compute_attributions_with_checks(m, xb, tb, e, generator=torch.Generator().manual_seed(0))

    records, _ = cascading_randomization(model, "shallowfbcspnet", x, t, explain,
                                         ["saliency", "integrated_gradients"], seed=0)
    n_stages = len(CASCADE_STAGES["shallowfbcspnet"]) + 1
    ig = [r for r in records if r["explainer"] == "integrated_gradients"]
    assert len(ig) == 2 * n_stages
    assert all(r["ig_steps"] in cfg.IG_STEP_SCHEDULE and np.isfinite(r["ig_completeness_gap"]) for r in ig)
    assert not any("ig_steps" in r for r in records if r["explainer"] == "saliency")
