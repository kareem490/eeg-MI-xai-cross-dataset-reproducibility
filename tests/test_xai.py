import numpy as np
import pytest
import torch
import torch.nn as nn

from src import config as cfg
from src.models import get_model
from src.xai import (absolute_mass_normalize, adaptive_integrated_gradients, compute_attributions,
                     compute_attributions_with_checks, integrated_gradients, smoothgrad)


class Recorder(nn.Module):
    """Linear classifier that stores the inputs it receives."""

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(cfg.N_CHANNELS * cfg.N_TIMES, 2)
        self.seen = []

    def forward(self, x):
        self.seen.append(x.detach().clone())
        return self.linear(x.flatten(1))


@pytest.mark.parametrize("explainer", cfg.EXPLAINERS)
def test_attribution_shapes(explainer):
    model = get_model("eegnet").eval()
    x = torch.randn(3, cfg.N_CHANNELS, cfg.N_TIMES)
    attr = compute_attributions(model, x, torch.tensor([0, 1, 1]), explainer,
                                generator=torch.Generator().manual_seed(0))
    assert attr.shape == x.shape
    assert torch.isfinite(attr).all()


def test_smoothgrad_noise_is_relative_to_trial_sd():
    model = Recorder()
    x = torch.randn(4, cfg.N_CHANNELS, cfg.N_TIMES) * torch.tensor([1.0, 3.0, 0.5, 10.0]).view(-1, 1, 1)
    smoothgrad(model, x, torch.zeros(4, dtype=torch.long), generator=torch.Generator().manual_seed(0),
               n_samples=32)
    noisy = torch.cat(model.seen).view(4, 32, cfg.N_CHANNELS, cfg.N_TIMES)
    noise_sd = (noisy - x.unsqueeze(1)).flatten(1).std(dim=1)
    expected = cfg.SMOOTHGRAD_NOISE_RATIO * x.flatten(1).std(dim=1)
    np.testing.assert_allclose(noise_sd.numpy(), expected.numpy(), rtol=0.02)


def test_smoothgrad_equals_saliency_for_linear_model():
    model = Recorder()
    x = torch.randn(2, cfg.N_CHANNELS, cfg.N_TIMES)
    t = torch.tensor([0, 1])
    sg = compute_attributions(model, x, t, "smoothgrad", generator=torch.Generator().manual_seed(0))
    sal = compute_attributions(model, x, t, "saliency")
    torch.testing.assert_close(sg, sal)


def test_absolute_mass_normalization():
    a = torch.randn(3, cfg.N_CHANNELS, cfg.N_TIMES)
    n = absolute_mass_normalize(a)
    np.testing.assert_allclose(n.sum(dim=(1, 2)).numpy(), 1.0, rtol=1e-5)
    assert (n >= 0).all()


class LogPower(nn.Module):
    """Class-0 logit = log of the mean signal power. For trials of ordinary power almost all of the
    change from the zero baseline happens close to the baseline, as in ShallowFBCSPNet."""

    def forward(self, x):
        logit = torch.log(x.pow(2).mean(dim=(1, 2)) + 1e-10)
        return torch.stack([logit, torch.zeros_like(logit)], dim=1)


class SumLogit(nn.Module):
    def forward(self, x):
        s = x.sum(dim=(1, 2))
        return torch.stack([s, -s], dim=1)


def _relative_gap(check):
    return np.abs(check["ig_completeness_gap"]) / np.abs(check["ig_output_change"])


@pytest.mark.parametrize("name", ["eegnet", "shallowfbcspnet", "eegconformer"])
def test_integrated_gradients_completeness(name):
    torch.manual_seed(0)
    model = get_model(name).eval()
    x = torch.randn(4, cfg.N_CHANNELS, cfg.N_TIMES)
    targets = model(x).argmax(dim=1)
    attr, check = compute_attributions_with_checks(model, x, targets, "integrated_gradients")
    passed = _relative_gap(check) <= cfg.IG_COMPLETENESS_TOLERANCE
    assert np.all(passed | (check["ig_steps"] == cfg.IG_STEP_SCHEDULE[-1]))
    assert np.all((check["ig_baseline_p_pred"] >= 0) & (check["ig_baseline_p_pred"] <= 1))
    torch.testing.assert_close(attr, compute_attributions(model, x, targets, "integrated_gradients"))


def test_adaptive_steps_redo_only_failing_trials():
    x = torch.randn(4, cfg.N_CHANNELS, cfg.N_TIMES)
    x[2:] *= 1e-5
    targets = torch.zeros(4, dtype=torch.long)
    model = LogPower()
    attr, check = adaptive_integrated_gradients(model, x, targets)
    first = integrated_gradients(model, x, targets, n_steps=cfg.IG_STEP_SCHEDULE[0])
    np.testing.assert_array_equal(check["ig_steps"][2:], cfg.IG_STEP_SCHEDULE[0])
    torch.testing.assert_close(attr[2:], first[2:], rtol=0, atol=0)
    assert np.all(check["ig_steps"][:2] > cfg.IG_STEP_SCHEDULE[0])
    assert np.all(_relative_gap(check) <= cfg.IG_COMPLETENESS_TOLERANCE)
    for i in range(2):
        alone = integrated_gradients(model, x[i:i + 1], targets[i:i + 1], n_steps=int(check["ig_steps"][i]))
        torch.testing.assert_close(attr[i:i + 1], alone)


def test_adaptive_schedule_order_and_last_entry(monkeypatch):
    """Trial i passes from need[i] steps on; trial 3 never passes and keeps its last map."""
    import src.xai as xai

    need = torch.tensor([10, 20, 40, 1000])
    calls = []

    def fake_integrated_gradients(model, x, targets, n_steps=None, baselines=None):
        calls.append((n_steps, len(x)))
        trial = (x[:, 0, 0] / 100).round().long() - 1
        return x * (1 + 0.5 * (n_steps < need[trial]).float()).view(-1, 1, 1)

    monkeypatch.setattr(xai, "integrated_gradients", fake_integrated_gradients)
    x = torch.rand(4, cfg.N_CHANNELS, cfg.N_TIMES) + 0.1
    x[:, 0, 0] = 100 * torch.arange(1, 5, dtype=x.dtype)
    attr, check = xai.adaptive_integrated_gradients(SumLogit(), x, torch.zeros(4, dtype=torch.long),
                                                    schedule=[10, 20, 40], tolerance=0.05)
    assert calls == [(10, 4), (20, 3), (40, 2)]
    np.testing.assert_array_equal(check["ig_steps"], [10, 20, 40, 40])
    np.testing.assert_allclose(_relative_gap(check), [0, 0, 0, 0.5], atol=1e-5)
    torch.testing.assert_close(attr[:3], x[:3])
    torch.testing.assert_close(attr[3], 1.5 * x[3])


def test_completeness_reference_with_noise_baseline():
    model = SumLogit()
    x = torch.randn(3, cfg.N_CHANNELS, cfg.N_TIMES)
    base = torch.randn(3, cfg.N_CHANNELS, cfg.N_TIMES)
    targets = torch.tensor([0, 1, 0])
    attr, check = adaptive_integrated_gradients(model, x, targets, baselines=base)
    sign = torch.tensor([1.0, -1.0, 1.0])
    expected = sign * (x - base).sum(dim=(1, 2))
    np.testing.assert_allclose(check["ig_output_change"], expected.numpy(), rtol=1e-4)
    np.testing.assert_allclose(attr.sum(dim=(1, 2)).numpy(), expected.numpy(), rtol=1e-4)


def test_cached_gauss_legendre_rule_equals_captum_rule():
    from captum.attr._utils.approximation_methods import approximation_parameters

    step_sizes, alphas = approximation_parameters(cfg.IG_METHOD)
    for n in (50, 300):
        nodes, weights = np.polynomial.legendre.leggauss(n)
        assert step_sizes(n) == (0.5 * weights).tolist()
        assert alphas(n) == (0.5 * (1 + nodes)).tolist()


def test_internal_batch_keeps_short_paths_and_caps_long_ones():
    from src.xai import _internal_batch

    assert _internal_batch(50) == cfg.ATTRIBUTION_INTERNAL_BATCH // 50 * 50
    assert _internal_batch(4000) == cfg.ATTRIBUTION_INTERNAL_BATCH
