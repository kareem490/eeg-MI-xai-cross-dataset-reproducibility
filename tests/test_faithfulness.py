import numpy as np
import torch

from src import config as cfg
from src.faithfulness import (FaithfulnessEvaluator, block_index_map, fraction_block_counts, interpolate_masked,
                              one_sided_power_to_std, reference_faithfulness, source_noise, source_power_amplitude)
from src.models import get_model


def _np_interp_reference(x, mask):
    out = x.copy()
    for i in range(x.shape[0]):
        for c in range(x.shape[1]):
            m = mask[i, c]
            if m.all():
                out[i, c] = 0.0
            elif m.any():
                keep = np.flatnonzero(~m)
                out[i, c, m] = np.interp(np.flatnonzero(m), keep, x[i, c, keep])
    return out


def test_interpolation_matches_numpy_interp():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(6, 4, 64)).astype(np.float64)
    mask = rng.random((6, 4, 64)) < 0.4
    mask[0, 0] = True
    mask[1, 1, :10] = True
    mask[2, 2, -7:] = True
    got = interpolate_masked(torch.as_tensor(x), torch.as_tensor(mask)).numpy()
    np.testing.assert_allclose(got, _np_interp_reference(x, mask), atol=1e-10)


def test_block_geometry():
    ids = block_index_map(cfg.N_CHANNELS, cfg.N_TIMES, cfg.BLOCK_TIME_SAMPLES)
    n_blocks = int(ids.max()) + 1
    assert n_blocks == cfg.N_CHANNELS * cfg.N_TIMES // cfg.BLOCK_TIME_SAMPLES
    assert torch.bincount(ids).eq(cfg.BLOCK_TIME_SAMPLES).all()
    assert fraction_block_counts(630) == [32, 63, 94, 126, 189, 252, 315]


def test_source_noise_matches_source_spectrum_and_variance():
    rng = np.random.default_rng(0)
    t = np.arange(cfg.N_TIMES) / cfg.SAMPLING_RATE
    X = (np.sin(2 * np.pi * 10 * t) * rng.normal(1, 0.1, size=(400, cfg.N_CHANNELS, 1))
         + 0.3 * rng.normal(size=(400, cfg.N_CHANNELS, cfg.N_TIMES))).astype(np.float32)
    amp = torch.as_tensor(source_power_amplitude(X))
    noise = source_noise(2000, amp, cfg.N_TIMES, torch.Generator().manual_seed(0)).numpy()
    np.testing.assert_allclose(noise.std(axis=(0, 2)), X.std(axis=(0, 2)), rtol=0.05)
    np.testing.assert_allclose(one_sided_power_to_std(amp.double() ** 2, cfg.N_TIMES).numpy(),
                               np.sqrt((X.astype(np.float64) ** 2).mean(axis=(0, 2))), rtol=1e-4)
    psd_noise = (np.abs(np.fft.rfft(noise, axis=-1)) ** 2).mean(axis=0)
    peak = int(round(10 * cfg.N_TIMES / cfg.SAMPLING_RATE))
    assert np.all(psd_noise.argmax(axis=-1) == peak)


def test_vectorized_faithfulness_matches_reference_loop():
    torch.manual_seed(0)
    model = get_model("eegnet").eval()
    for p in model.parameters():
        p.data.normal_(0, 0.3)
    x = torch.randn(2, cfg.N_CHANNELS, cfg.N_TIMES)
    attrs = {"a": torch.randn_like(x), "b": torch.randn_like(x)}
    targets = torch.tensor([0, 1])
    evaluator = FaithfulnessEvaluator(model, torch.ones(cfg.N_CHANNELS, cfg.N_TIMES // 2 + 1),
                                      torch.device("cpu"), torch.Generator().manual_seed(0))
    n_blocks = evaluator.n_blocks
    gen = torch.Generator().manual_seed(1)
    pseudo = torch.stack([torch.randperm(n_blocks, generator=gen) for _ in range(2)])
    baseline_orders = torch.stack([torch.stack([torch.randperm(n_blocks, generator=gen)
                                                for _ in range(cfg.N_RANDOM_PERTURBATION_REPEATS)])
                                   for _ in range(2)])
    evaluator._random_orders = lambda B, n: pseudo.unsqueeze(1) if n == 1 else baseline_orders
    result = evaluator.evaluate(x, attrs, targets)["P1"]
    for i in range(2):
        for name in attrs:
            ref = reference_faithfulness(model, x[i].numpy(), attrs[name][i].numpy(), int(targets[i]), "P1",
                                         baseline_orders[i].numpy())
            for key in ("auc_morf", "auc_lerf", "F1", "F2"):
                np.testing.assert_allclose(result[name][key][i], ref[key], atol=1e-5)
        np.testing.assert_allclose(result["auc_random"][i], ref["auc_random"], atol=1e-5)


def test_p2_replaces_only_selected_blocks():
    model = get_model("eegnet").eval()
    evaluator = FaithfulnessEvaluator(model, torch.ones(cfg.N_CHANNELS, cfg.N_TIMES // 2 + 1),
                                      torch.device("cpu"), torch.Generator().manual_seed(0))
    captured = []
    original_forward = model.forward
    model.forward = lambda z: (captured.append(z.clone()), original_forward(z))[1]
    x = torch.randn(1, cfg.N_CHANNELS, cfg.N_TIMES)
    masks = torch.zeros(1, evaluator.n_blocks, dtype=torch.bool)
    masks[0, :30] = True
    evaluator._probabilities(x, masks, torch.tensor([0]), torch.tensor([0]), "P2")
    changed = (captured[-1][0] != x[0])
    assert changed[0].all()
    assert not changed[1:].any()
