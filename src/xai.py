"""Gradient-based attributions with respect to a chosen class logit."""

from functools import lru_cache
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from captum.attr import IntegratedGradients
from captum.attr._utils import approximation_methods

from src import config as cfg


@lru_cache(maxsize=None)
def _gauss_legendre(n_steps: int) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    """Step sizes and nodes of the n-point Gauss-Legendre rule on [0, 1], computed as in Captum.

    numpy obtains the nodes from an eigendecomposition whose cost grows with the cube of the
    number of steps (seconds for thousands of steps), and Captum repeats it in every call, so
    the rule is computed once per number of steps.
    """
    nodes, weights = np.polynomial.legendre.leggauss(n_steps)
    return tuple((0.5 * weights).tolist()), tuple((0.5 * (1 + nodes)).tolist())


def _cached_gauss_legendre_builders():
    return (lambda n: list(_gauss_legendre(n)[0])), (lambda n: list(_gauss_legendre(n)[1]))


approximation_methods.gauss_legendre_builders = _cached_gauss_legendre_builders


def _input_gradients(model: nn.Module, x: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    x = x.detach().requires_grad_(True)
    logits = model(x)
    selected = logits.gather(1, targets.view(-1, 1)).sum()
    (grad,) = torch.autograd.grad(selected, x)
    return grad.detach()


def saliency(model, x, targets):
    return _input_gradients(model, x, targets)


def gradient_input(model, x, targets):
    return x * _input_gradients(model, x, targets)


def _internal_batch(n_steps: int) -> int:
    """Interpolated inputs per Captum pass: the largest multiple of n_steps within ATTRIBUTION_INTERNAL_BATCH,
    or ATTRIBUTION_INTERNAL_BATCH itself for longer paths."""
    if n_steps > cfg.ATTRIBUTION_INTERNAL_BATCH:
        return cfg.ATTRIBUTION_INTERNAL_BATCH
    return cfg.ATTRIBUTION_INTERNAL_BATCH // n_steps * n_steps


def integrated_gradients(model, x, targets, n_steps: Optional[int] = None, baselines: Optional[torch.Tensor] = None):
    """Integrated Gradients with a fixed number of Gauss-Legendre steps.

    The default baseline is all zeros, i.e. the source-training mean in scaled space.
    """
    n_steps = cfg.IG_STEP_SCHEDULE[0] if n_steps is None else n_steps
    baselines = torch.zeros_like(x) if baselines is None else baselines
    ig = IntegratedGradients(model)
    attr = ig.attribute(x, baselines=baselines, target=targets, n_steps=n_steps,
                        method=cfg.IG_METHOD, internal_batch_size=_internal_batch(n_steps))
    return attr.detach()


def completeness_reference(model: nn.Module, x: torch.Tensor, targets: torch.Tensor,
                           baselines: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Change of the target logit from the baseline to the input, and the target probability at the baseline."""
    baselines = torch.zeros_like(x) if baselines is None else baselines
    index = targets.view(-1, 1)
    with torch.no_grad():
        logit_input = model(x).float().gather(1, index).squeeze(1)
        baseline_logits = model(baselines).float()
    change = logit_input - baseline_logits.gather(1, index).squeeze(1)
    return change, torch.softmax(baseline_logits, dim=1).gather(1, index).squeeze(1)


def adaptive_integrated_gradients(model: nn.Module, x: torch.Tensor, targets: torch.Tensor,
                                  baselines: Optional[torch.Tensor] = None, schedule: Optional[Sequence[int]] = None,
                                  tolerance: Optional[float] = None) -> Tuple[torch.Tensor, Dict[str, np.ndarray]]:
    """Integrated Gradients with the number of steps chosen per trial by the completeness check.

    Completeness (Sundararajan et al., 2017) requires the attributions of a trial to sum to
    F(x) - F(baseline) of the target logit. Every trial is attributed with the first number of
    steps in `schedule`. A trial whose relative gap |sum(A) - (F(x) - F(baseline))| / |F(x) - F(baseline)|
    exceeds `tolerance` is recomputed with the next number of steps until it passes or the
    schedule ends, and keeps the map of its last computation.

    Returns the maps and, per trial, the logit change ('ig_output_change'), the gap of the
    returned map ('ig_completeness_gap'), the target probability at the baseline
    ('ig_baseline_p_pred') and the number of steps used ('ig_steps').
    """
    schedule = cfg.IG_STEP_SCHEDULE if schedule is None else schedule
    tolerance = cfg.IG_COMPLETENESS_TOLERANCE if tolerance is None else tolerance
    baselines = torch.zeros_like(x) if baselines is None else baselines
    change, p_baseline = completeness_reference(model, x, targets, baselines)
    attr = integrated_gradients(model, x, targets, n_steps=schedule[0], baselines=baselines)
    gap = attr.float().sum(dim=(1, 2)) - change
    steps = torch.full_like(change, schedule[0])
    for n_steps in schedule[1:]:
        failing = torch.nonzero(gap.abs() / change.abs().clamp_min(cfg.EPSILON) > tolerance).squeeze(1)
        if len(failing) == 0:
            break
        redo = integrated_gradients(model, x[failing], targets[failing], n_steps=n_steps, baselines=baselines[failing])
        attr[failing] = redo
        gap[failing] = redo.float().sum(dim=(1, 2)) - change[failing]
        steps[failing] = n_steps
    check = {"ig_output_change": change, "ig_completeness_gap": gap, "ig_baseline_p_pred": p_baseline,
             "ig_steps": steps}
    return attr, {k: v.cpu().numpy() for k, v in check.items()}


def smoothgrad(model, x, targets, generator: Optional[torch.Generator] = None,
               n_samples: Optional[int] = None, noise_ratio: Optional[float] = None):
    """Mean input gradient over Gaussian-perturbed copies of each trial.

    The noise standard deviation is `noise_ratio` times the standard deviation of
    the individual trial, so the relative noise level is identical across datasets.
    """
    n_samples = cfg.SMOOTHGRAD_SAMPLES if n_samples is None else n_samples
    noise_ratio = cfg.SMOOTHGRAD_NOISE_RATIO if noise_ratio is None else noise_ratio
    sigma = noise_ratio * x.flatten(1).std(dim=1).clamp_min(cfg.EPSILON)
    per_chunk = max(1, cfg.ATTRIBUTION_INTERNAL_BATCH // n_samples)
    out = torch.empty_like(x)
    for start in range(0, len(x), per_chunk):
        xb = x[start:start + per_chunk]
        tb = targets[start:start + per_chunk]
        noise = torch.randn((len(xb), n_samples) + tuple(xb.shape[1:]), generator=generator,
                            device=xb.device, dtype=xb.dtype)
        noisy = xb.unsqueeze(1) + noise * sigma[start:start + per_chunk].view(-1, 1, 1, 1)
        grads = _input_gradients(model, noisy.flatten(0, 1), tb.repeat_interleave(n_samples))
        out[start:start + per_chunk] = grads.view(len(xb), n_samples, *xb.shape[1:]).mean(dim=1)
    return out


def compute_attributions_with_checks(model: nn.Module, x: torch.Tensor, targets: torch.Tensor, explainer: str,
                                     generator: Optional[torch.Generator] = None
                                     ) -> Tuple[torch.Tensor, Dict[str, np.ndarray]]:
    """Raw attribution maps of shape (B, C, T) for the logit of `targets`, with per-trial diagnostics.

    The diagnostics are the completeness check of Integrated Gradients (see
    adaptive_integrated_gradients); the other explainers return none.
    """
    model.eval()
    targets = targets.long().to(x.device)
    if explainer == "saliency":
        return saliency(model, x, targets), {}
    if explainer == "gradient_input":
        return gradient_input(model, x, targets), {}
    if explainer == "integrated_gradients":
        return adaptive_integrated_gradients(model, x, targets)
    if explainer == "smoothgrad":
        return smoothgrad(model, x, targets, generator=generator), {}
    raise ValueError(f"Unknown explainer '{explainer}'. Supported: {cfg.EXPLAINERS}")


def compute_attributions(model: nn.Module, x: torch.Tensor, targets: torch.Tensor, explainer: str,
                         generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Raw attribution maps of shape (B, C, T) for the logit of `targets`."""
    return compute_attributions_with_checks(model, x, targets, explainer, generator=generator)[0]


def absolute_mass_normalize(attr: torch.Tensor) -> torch.Tensor:
    """|A| / (sum over channels and time of |A| + eps), per trial."""
    a = attr.abs()
    return a / (a.sum(dim=(-2, -1), keepdim=True) + cfg.EPSILON)
