"""Model training with subject-level early stopping, scaling and inference utilities."""

import copy
import random
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from src import config as cfg


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = not cfg.DETERMINISTIC
    torch.backends.cudnn.deterministic = cfg.DETERMINISTIC


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def compute_scaling(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Per-channel mean and standard deviation over trials and time."""
    mean = X.mean(axis=(0, 2), keepdims=True, dtype=np.float64)
    std = X.std(axis=(0, 2), keepdims=True, dtype=np.float64)
    return mean[0].astype(np.float32), (std[0] + cfg.EPSILON).astype(np.float32)


def apply_scaling(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((X - mean) / std).astype(np.float32)


def make_criterion(y: np.ndarray, device: torch.device) -> nn.Module:
    """Cross-entropy, class-weighted only when the predefined imbalance threshold is exceeded."""
    counts = np.bincount(y, minlength=cfg.N_CLASSES).astype(np.float64)
    if counts.min() > 0 and counts.max() / counts.min() > cfg.CLASS_IMBALANCE_THRESHOLD:
        weights = torch.tensor(counts.sum() / (len(counts) * counts), dtype=torch.float32, device=device)
        return nn.CrossEntropyLoss(weight=weights)
    return nn.CrossEntropyLoss()


@dataclass
class TrainResult:
    model: nn.Module
    best_epoch: int
    n_epochs: int
    train_loss: List[float] = field(default_factory=list)
    val_loss: List[float] = field(default_factory=list)


def train_model(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    seed: int,
    device: Optional[torch.device] = None,
    max_epochs: Optional[int] = None,
    patience: Optional[int] = None,
    lr: Optional[float] = None,
    batch_size: Optional[int] = None,
    use_amp: Optional[bool] = None,
) -> TrainResult:
    """AdamW training with early stopping on validation-subject loss.

    Data are kept on the device and mini-batches are drawn from a seeded generator.
    The returned model holds a deep copy of the weights from the epoch with the
    lowest validation loss.
    """
    device = device or get_device()
    max_epochs = cfg.MAX_EPOCHS if max_epochs is None else max_epochs
    patience = cfg.PATIENCE if patience is None else patience
    lr = cfg.LEARNING_RATE if lr is None else lr
    batch_size = cfg.BATCH_SIZE if batch_size is None else batch_size
    use_amp = (cfg.USE_AMP if use_amp is None else use_amp) and device.type == "cuda"

    set_seed(seed)
    model = model.to(device)
    Xt = torch.as_tensor(X_train, dtype=torch.float32, device=device)
    yt = torch.as_tensor(y_train, dtype=torch.long, device=device)
    Xv = torch.as_tensor(X_val, dtype=torch.float32, device=device)
    yv = torch.as_tensor(y_val, dtype=torch.long, device=device)
    criterion = make_criterion(np.asarray(y_train), device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    generator = torch.Generator().manual_seed(seed)

    result = TrainResult(model=model, best_epoch=-1, n_epochs=0)
    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    stale = 0
    n = len(yt)
    for epoch in range(max_epochs):
        model.train()
        order = torch.randperm(n, generator=generator).to(device)
        running, seen = 0.0, 0
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = criterion(model(Xt[idx]), yt[idx])
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += loss.item() * len(idx)
            seen += len(idx)
        val_loss = float(criterion(predict_logits(model, Xv), yv).item())
        result.train_loss.append(running / seen)
        result.val_loss.append(val_loss)
        result.n_epochs = epoch + 1
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            result.best_epoch = epoch
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return result


@torch.no_grad()
def predict_logits(model: nn.Module, X: torch.Tensor, batch_size: int = 1024) -> torch.Tensor:
    model.eval()
    return torch.cat([model(X[i:i + batch_size]) for i in range(0, len(X), batch_size)]).float()


def predict_proba(model: nn.Module, X: np.ndarray, device: Optional[torch.device] = None,
                  batch_size: int = 1024) -> np.ndarray:
    device = device or next(model.parameters()).device
    out = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.as_tensor(X[i:i + batch_size], dtype=torch.float32, device=device)
            out.append(torch.softmax(model(xb).float(), dim=1).cpu().numpy())
    return np.concatenate(out).astype(np.float64)
