"""Cascading parameter randomization (Adebayo et al., 2018).

Stages follow each architecture from the classification head back to the first
temporal convolution. At each stage the listed modules are re-initialized with
PyTorch's default initialization for their type; normalization layers are reset to
identity affine parameters while their running statistics are kept, so the network
still receives inputs on the scale seen during training. Similarity to the original
attribution is reported as Spearman correlation of signed and of absolute maps.
"""

import copy
import math
from typing import Callable, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

CASCADE_STAGES: Dict[str, List[List[str]]] = {
    "eegnet": [
        ["final_layer"],
        ["conv_separable_depth", "conv_separable_point", "bnorm_2"],
        ["conv_spatial", "bnorm_1"],
        ["conv_temporal", "bnorm_temporal"],
    ],
    "shallowfbcspnet": [
        ["final_layer"],
        ["conv_time_spat.conv_spat", "bnorm"],
        ["conv_time_spat.conv_time"],
    ],
    "eegconformer": [
        ["final_layer"],
        ["fc"],
        ["transformer.5"],
        ["transformer.4"],
        ["transformer.3"],
        ["transformer.2"],
        ["transformer.1"],
        ["transformer.0"],
        ["patch_embedding.projection"],
        ["patch_embedding.shallownet.1", "patch_embedding.shallownet.2"],
        ["patch_embedding.shallownet.0"],
    ],
}


def _reinit_weight(weight: torch.Tensor, bias: torch.Tensor = None) -> None:
    """PyTorch's default Linear/Conv initialization applied to raw tensors."""
    nn.init.kaiming_uniform_(weight, a=math.sqrt(5))
    if bias is not None:
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(weight)
        bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0.0
        nn.init.uniform_(bias, -bound, bound)


@torch.no_grad()
def reinitialize(module: nn.Module) -> None:
    for sub in module.modules():
        if isinstance(sub, (nn.modules.batchnorm._BatchNorm, nn.LayerNorm)):
            if sub.weight is not None:
                nn.init.ones_(sub.weight)
            if sub.bias is not None:
                nn.init.zeros_(sub.bias)
        elif isinstance(sub, (nn.Conv1d, nn.Conv2d, nn.Linear)):
            parametrizations = getattr(sub, "parametrizations", None)
            if parametrizations is not None and "weight" in parametrizations:
                weight = parametrizations["weight"].original
            else:
                weight = sub.weight
            _reinit_weight(weight, sub.bias)


def _rank(x: torch.Tensor) -> torch.Tensor:
    return x.argsort(dim=1).argsort(dim=1).double()


def batched_spearman(a: torch.Tensor, b: torch.Tensor) -> np.ndarray:
    """Row-wise Spearman correlation of flattened maps (continuous values, ties negligible)."""
    ra = _rank(a.flatten(1))
    rb = _rank(b.flatten(1))
    ra = ra - ra.mean(dim=1, keepdim=True)
    rb = rb - rb.mean(dim=1, keepdim=True)
    den = (ra.norm(dim=1) * rb.norm(dim=1)).clamp_min(1e-12)
    return ((ra * rb).sum(dim=1) / den).cpu().numpy()


def _stage_records(explainer: str, stage: int, stage_name: str, signed: np.ndarray, absolute: np.ndarray,
                   diagnostics: Dict[str, np.ndarray]) -> List[dict]:
    return [{"explainer": explainer, "trial": i, "stage": stage, "stage_name": stage_name,
             "rho_signed": float(signed[i]), "rho_abs": float(absolute[i]),
             **{k: float(v[i]) for k, v in diagnostics.items()}} for i in range(len(signed))]


def cascading_randomization(model: nn.Module, architecture: str, x: torch.Tensor, targets: torch.Tensor,
                            explain: Callable[[nn.Module, torch.Tensor, torch.Tensor, str],
                                              Tuple[torch.Tensor, Dict[str, np.ndarray]]],
                            explainers: List[str], seed: int):
    """Runs the cascade and returns per-trial similarity records and the fully randomized model.

    `explain(model, x, targets, explainer)` returns the attribution map and a dict of per-trial
    diagnostics, possibly empty, which are added to that explainer's records. It must be
    deterministic for a fixed model, so stochastic explainers should draw their noise from a
    freshly seeded generator.
    """
    randomized = copy.deepcopy(model).eval()
    stages = CASCADE_STAGES[architecture]
    original, records = {}, []
    ones = np.ones(len(x))
    for e in explainers:
        original[e], diagnostics = explain(randomized, x, targets, e)
        records.extend(_stage_records(e, 0, "original", ones, ones, diagnostics))
    torch.manual_seed(seed)
    named = dict(randomized.named_modules())
    for s, names in enumerate(stages, start=1):
        for name in names:
            reinitialize(named[name])
        for e in explainers:
            attr, diagnostics = explain(randomized, x, targets, e)
            records.extend(_stage_records(e, s, "+".join(names), batched_spearman(original[e], attr),
                                          batched_spearman(original[e].abs(), attr.abs()), diagnostics))
    return records, randomized
