"""Common detector constructor for the adapted baselines."""

import torch
from .model import OrientedRTDETR


def build(mode='fusion', seed=42):
    """Use the exact existing RT-DETRv2 detection/OBB definition on CPU."""
    assert mode in ('rgb', 'ir', 'fusion')
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = OrientedRTDETR(mode)
    assert next(model.parameters()).device.type == 'cpu'
    assert model.detector.config.num_queries == 300
    assert len(model.oriented) == 6
    assert all(layer.out_features == 6 for layer in model.oriented)
    assert all(layer.out_features == 5 for layer in model.detector.class_embed)
    return model
