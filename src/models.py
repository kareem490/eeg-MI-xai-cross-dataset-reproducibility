"""Classifier set, instantiated with braindecode defaults."""

import torch.nn as nn
from braindecode.models import EEGConformer, EEGNet, ShallowFBCSPNet

from src import config as cfg

_ARCHITECTURES = {
    "eegnet": EEGNet,
    "shallowfbcspnet": ShallowFBCSPNet,
    "eegconformer": EEGConformer,
}


def get_model(name: str) -> nn.Module:
    """Returns an untrained model that maps (batch, 21, 480) inputs to two raw logits."""
    key = name.lower()
    if key not in _ARCHITECTURES:
        raise ValueError(f"Unknown architecture '{name}'. Supported: {list(_ARCHITECTURES)}")
    return _ARCHITECTURES[key](n_chans=cfg.N_CHANNELS, n_outputs=cfg.N_CLASSES, n_times=cfg.N_TIMES)
