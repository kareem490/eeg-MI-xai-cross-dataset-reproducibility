import numpy as np
import torch
import torch.nn as nn

from src import config as cfg
from src.splits import loso_split, replicate_split, source_folds
from src.training import apply_scaling, compute_scaling, make_criterion, predict_logits, train_model


class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(cfg.N_CHANNELS * 8, 32), nn.ReLU(), nn.Linear(32, 2))

    def forward(self, x):
        return self.net(x[..., :8])


def test_early_stopping_restores_best_epoch_weights():
    rng = np.random.default_rng(0)
    X_train = rng.normal(size=(64, cfg.N_CHANNELS, cfg.N_TIMES)).astype(np.float32)
    y_train = rng.integers(0, 2, 64)
    X_val = rng.normal(size=(32, cfg.N_CHANNELS, cfg.N_TIMES)).astype(np.float32)
    y_val = rng.integers(0, 2, 32)
    result = train_model(TinyNet(), X_train, y_train, X_val, y_val, seed=0, device=torch.device("cpu"),
                         max_epochs=40, patience=5, lr=1e-2, batch_size=16, use_amp=False)
    assert result.n_epochs > result.best_epoch + 1, "training must continue past the best epoch for this test"
    with torch.no_grad():
        loss = nn.CrossEntropyLoss()(predict_logits(result.model, torch.as_tensor(X_val)), torch.as_tensor(y_val))
    assert np.isclose(loss.item(), min(result.val_loss), atol=1e-5)
    assert np.isclose(loss.item(), result.val_loss[result.best_epoch], atol=1e-5)


def test_scaling_uses_given_data_only():
    rng = np.random.default_rng(1)
    X = rng.normal(loc=3.0, scale=2.0, size=(50, cfg.N_CHANNELS, 40)).astype(np.float32)
    mean, std = compute_scaling(X)
    Z = apply_scaling(X, mean, std)
    np.testing.assert_allclose(Z.mean(axis=(0, 2)), 0, atol=1e-4)
    np.testing.assert_allclose(Z.std(axis=(0, 2)), 1, atol=1e-4)


def test_class_weights_only_above_threshold():
    device = torch.device("cpu")
    assert make_criterion(np.array([0] * 50 + [1] * 50), device).weight is None
    assert make_criterion(np.array([0] * 80 + [1] * 20), device).weight is not None


def test_loso_split_is_subject_disjoint_and_deterministic():
    subjects = np.repeat(np.arange(1, 10), 5)
    train, val = loso_split(subjects, 4)
    assert 4 not in train and 4 not in val
    assert set(train).isdisjoint(val)
    assert len(train) + len(val) == 8
    np.testing.assert_array_equal(loso_split(subjects, 4)[1], val)


def test_source_folds_partition_all_subjects():
    subjects = np.arange(1, 110)
    folds = source_folds(subjects)
    assert len(folds) == cfg.N_SOURCE_FOLDS
    assert sorted(np.concatenate(folds).tolist()) == subjects.tolist()
    for k in range(cfg.N_SOURCE_FOLDS):
        split = replicate_split(subjects, k)
        parts = [set(split["held_out"]), set(split["train"]), set(split["validation"])]
        assert sum(len(p) for p in parts) == len(subjects)
        assert parts[0].isdisjoint(parts[1]) and parts[0].isdisjoint(parts[2]) and parts[1].isdisjoint(parts[2])
