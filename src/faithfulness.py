"""Structured-perturbation faithfulness, vectorized on the GPU.

Each trial is partitioned into channel x 100-ms blocks. Blocks are removed in
most-relevant-first (MoRF), least-relevant-first (LeRF) and random order, and the
predicted-class probability is tracked across the configured perturbation fractions.

    F1 = AUC_random - AUC_MoRF
    F2 = AUC_LeRF  - AUC_MoRF

Orders are ranked by raw attribution magnitude summed within each block. The random
baseline uses N_RANDOM_PERTURBATION_REPEATS independent block permutations, and a
random pseudo-explainer (one further permutation and its reverse) provides the
random-attribution sanity check. All orders are nested: the blocks removed at a
fraction are a superset of those removed at every smaller fraction. The same block
selections are used for both perturbation operators.
"""

from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

from src import config as cfg


def fraction_block_counts(n_blocks: int, fractions: List[float] = None) -> List[int]:
    fractions = cfg.PERTURBATION_FRACTIONS if fractions is None else fractions
    return [int(np.round(f * n_blocks)) for f in fractions]


def block_index_map(n_channels: int, n_times: int, block_len: int) -> torch.Tensor:
    """Block id of every (channel, sample), blocks numbered channel-major."""
    per_channel = int(np.ceil(n_times / block_len))
    t_block = torch.arange(n_times) // block_len
    return (torch.arange(n_channels).view(-1, 1) * per_channel + t_block.view(1, -1)).flatten()


def block_relevance(attr: torch.Tensor, block_ids: torch.Tensor, n_blocks: int) -> torch.Tensor:
    """R_b = sum of |A| over the samples of block b. attr: (B, C, T) -> (B, n_blocks)."""
    flat = attr.abs().flatten(1)
    out = torch.zeros(flat.shape[0], n_blocks, dtype=flat.dtype, device=flat.device)
    return out.index_add_(1, block_ids.to(flat.device), flat)


def interpolate_masked(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """P1: replaces masked samples by linear interpolation between the nearest unmasked samples.

    Matches numpy.interp: samples before the first or after the last unmasked sample
    take that sample's value; a fully masked channel is set to 0 (the source mean).
    """
    T = x.shape[-1]
    idx = torch.arange(T, device=x.device).expand_as(mask)
    left = torch.where(mask, torch.full_like(idx, -1), idx).cummax(dim=-1).values
    right = torch.where(mask, torch.full_like(idx, T), idx).flip(-1).cummin(dim=-1).values.flip(-1)
    has_left = left >= 0
    has_right = right < T
    x_left = x.gather(-1, left.clamp(min=0))
    x_right = x.gather(-1, right.clamp(max=T - 1))
    span = (right - left).clamp(min=1).to(x.dtype)
    weight = (idx - left).to(x.dtype) / span
    interior = x_left + weight * (x_right - x_left)
    filled = torch.where(has_left & has_right, interior,
                         torch.where(has_left, x_left, torch.where(has_right, x_right, torch.zeros_like(x))))
    return torch.where(mask, filled, x)


def source_noise(n: int, amplitude: torch.Tensor, n_times: int, generator: Optional[torch.Generator]) -> torch.Tensor:
    """Gaussian noise with the source-training mean power spectrum of each channel.

    amplitude: (C, n_times // 2 + 1) square root of the source power spectrum,
    |rfft(x)|^2 averaged over source-training trials. White noise has
    E|rfft|^2 = n_times, so rescaling its spectrum by amplitude / sqrt(n_times)
    yields noise whose expected spectrum, and hence channel variance, equals the source.
    """
    C = amplitude.shape[0]
    white = torch.randn((n, C, n_times), generator=generator, device=amplitude.device)
    spectrum = torch.fft.rfft(white, dim=-1) * (amplitude / np.sqrt(n_times))
    return torch.fft.irfft(spectrum, n=n_times, dim=-1)


def one_sided_power_to_std(power: torch.Tensor, n_times: int) -> torch.Tensor:
    """Root-mean-square amplitude implied by a one-sided |rfft|^2 spectrum (Parseval)."""
    weights = torch.full((power.shape[-1],), 2.0, device=power.device, dtype=power.dtype)
    weights[0] = 1.0
    if n_times % 2 == 0:
        weights[-1] = 1.0
    return ((power * weights).sum(dim=-1) / n_times ** 2).sqrt()


def source_power_amplitude(X_scaled: np.ndarray, batch: int = 512) -> np.ndarray:
    """Square root of the mean |rfft|^2 per channel over source-training trials."""
    total = None
    for i in range(0, len(X_scaled), batch):
        p = np.abs(np.fft.rfft(X_scaled[i:i + batch].astype(np.float64), axis=-1)) ** 2
        total = p.sum(axis=0) if total is None else total + p.sum(axis=0)
    return np.sqrt(total / len(X_scaled)).astype(np.float32)


class FaithfulnessEvaluator:
    """Computes MoRF, LeRF and random curves for a batch of trials and several explainers."""

    def __init__(self, model: nn.Module, noise_amplitude: torch.Tensor, device: torch.device,
                 generator: torch.Generator, forward_batch: int = None):
        self.model = model.eval()
        self.device = device
        self.generator = generator
        self.forward_batch = cfg.PERTURBATION_FORWARD_BATCH if forward_batch is None else forward_batch
        self.block_ids = block_index_map(cfg.N_CHANNELS, cfg.N_TIMES, cfg.BLOCK_TIME_SAMPLES).to(device)
        self.n_blocks = int(self.block_ids.max().item()) + 1
        self.counts = torch.tensor(fraction_block_counts(self.n_blocks), device=device)
        self.steps = np.array([0.0] + list(cfg.PERTURBATION_FRACTIONS))
        self.noise_amplitude = noise_amplitude.to(device)
        self.channel_std = one_sided_power_to_std(self.noise_amplitude.pow(2), cfg.N_TIMES)

    def _random_orders(self, B: int, n: int) -> torch.Tensor:
        keys = torch.rand((B, n, self.n_blocks), generator=self.generator, device=self.device)
        return keys.argsort(dim=-1)

    @torch.no_grad()
    def _probabilities(self, x: torch.Tensor, block_masks: torch.Tensor, trial_of: torch.Tensor,
                       targets: torch.Tensor, operator: str) -> torch.Tensor:
        probs = torch.empty(len(block_masks), device=self.device)
        C, T = x.shape[1:]
        for start in range(0, len(block_masks), self.forward_batch):
            sl = slice(start, start + self.forward_batch)
            owners = trial_of[sl]
            mask = block_masks[sl][:, self.block_ids].view(-1, C, T)
            xv = x[owners]
            if operator == "P1":
                xp = interpolate_masked(xv, mask)
            elif operator == "P2":
                if cfg.P2_NOISE_MODEL == "source_spectrum":
                    noise = source_noise(len(xv), self.noise_amplitude, T, self.generator)
                else:
                    noise = torch.randn(xv.shape, generator=self.generator, device=self.device) \
                        * self.channel_std.view(1, -1, 1)
                xp = torch.where(mask, noise, xv)
            else:
                raise ValueError(f"Unknown perturbation operator '{operator}'.")
            p = torch.softmax(self.model(xp).float(), dim=1)
            probs[sl] = p.gather(1, targets[owners].view(-1, 1)).squeeze(1)
        return probs

    @torch.no_grad()
    def evaluate(self, x: torch.Tensor, attributions: Dict[str, torch.Tensor],
                 targets: torch.Tensor) -> Dict[str, Dict[str, np.ndarray]]:
        """Faithfulness of every explainer plus the random pseudo-explainer.

        Returns a dict keyed by operator. Each entry holds, per explainer name,
        arrays of shape (B,) for 'auc_morf', 'auc_lerf', 'F1', 'F2', the shared
        'auc_random' and 'p_base', and curves of shape (B, n_fractions + 1).
        """
        B = x.shape[0]
        names = list(attributions) + [cfg.RANDOM_EXPLAINER]
        orders = [block_relevance(attributions[n], self.block_ids, self.n_blocks).argsort(
            dim=-1, descending=True, stable=True) for n in attributions]
        orders.append(self._random_orders(B, 1)[:, 0])
        morf = torch.stack(orders, dim=1)
        all_orders = torch.cat([morf, morf.flip(-1),
                                self._random_orders(B, cfg.N_RANDOM_PERTURBATION_REPEATS)], dim=1)
        n_orders = all_orders.shape[1]
        rank = torch.empty_like(all_orders)
        rank.scatter_(-1, all_orders,
                      torch.arange(self.n_blocks, device=self.device).expand_as(all_orders).contiguous())
        block_masks = (rank.unsqueeze(2) < self.counts.view(1, 1, -1, 1)).flatten(0, 2)
        n_frac = len(self.counts)
        trial_of = torch.arange(B, device=self.device).repeat_interleave(n_orders * n_frac)

        base = torch.softmax(self.model(x).float(), dim=1).gather(1, targets.view(-1, 1)).squeeze(1)
        E = len(names)
        results = {}
        for operator in cfg.PERTURBATION_OPERATORS:
            p = self._probabilities(x, block_masks, trial_of, targets, operator).view(B, n_orders, n_frac)
            curves = torch.cat([base.view(B, 1, 1).expand(B, n_orders, 1), p], dim=-1).cpu().numpy()
            auc = np.trapezoid(curves, self.steps, axis=-1)
            auc_random = auc[:, 2 * E:].mean(axis=1)
            random_curve = curves[:, 2 * E:].mean(axis=1)
            op = {"auc_random": auc_random, "random_curve": random_curve, "p_base": base.cpu().numpy()}
            for e, name in enumerate(names):
                op[name] = {
                    "auc_morf": auc[:, e],
                    "auc_lerf": auc[:, E + e],
                    "F1": auc_random - auc[:, e],
                    "F2": auc[:, E + e] - auc[:, e],
                    "morf_curve": curves[:, e],
                    "lerf_curve": curves[:, E + e],
                }
            results[operator] = op
        return results


def reference_faithfulness(model: nn.Module, x: np.ndarray, attr: np.ndarray, target: int, operator: str,
                           random_orders: np.ndarray, noise: Optional[np.ndarray] = None) -> Dict[str, float]:
    """Loop-based implementation of one trial, used to verify the vectorized evaluator in tests.

    random_orders: (R, n_blocks) permutations; noise: (C, T) replacement signal for P2.
    """
    C, T = x.shape
    bl = cfg.BLOCK_TIME_SAMPLES
    blocks = [(c, t, min(t + bl, T)) for c in range(C) for t in range(0, T, bl)]
    scores = np.array([np.abs(attr[c, a:b]).sum() for c, a, b in blocks])
    morf = np.argsort(-scores, kind="stable")
    counts = fraction_block_counts(len(blocks))
    steps = np.array([0.0] + list(cfg.PERTURBATION_FRACTIONS))

    def perturb(selected):
        out = x.copy()
        mask = np.zeros_like(x, dtype=bool)
        for i in selected:
            c, a, b = blocks[i]
            mask[c, a:b] = True
        if operator == "P1":
            for c in range(C):
                if mask[c].all():
                    out[c] = 0.0
                elif mask[c].any():
                    keep = np.where(~mask[c])[0]
                    out[c, mask[c]] = np.interp(np.where(mask[c])[0], keep, x[c, keep])
        else:
            out[mask] = noise[mask]
        return out

    def prob(sig):
        with torch.no_grad():
            logits = model(torch.as_tensor(sig[None], dtype=torch.float32))
        return float(torch.softmax(logits, dim=1)[0, target])

    def curve(order):
        return np.array([prob(x)] + [prob(perturb(order[:k])) for k in counts])

    auc_morf = np.trapezoid(curve(morf), steps)
    auc_lerf = np.trapezoid(curve(morf[::-1]), steps)
    auc_random = np.mean([np.trapezoid(curve(o), steps) for o in random_orders])
    return {"auc_morf": auc_morf, "auc_lerf": auc_lerf, "auc_random": auc_random,
            "F1": auc_random - auc_morf, "F2": auc_lerf - auc_morf}
