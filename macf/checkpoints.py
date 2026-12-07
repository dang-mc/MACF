"""Load the released MACF tensors with the published inference dtypes."""

from hashlib import sha256
import json
from pathlib import Path

from safetensors.torch import load_file
import torch

from .model import MACF


def verified_file(root, spec):
    path = root / spec['file']
    digest = sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    if digest.hexdigest() != spec['sha256']:
        raise ValueError(f'Checkpoint checksum does not match: {path}')
    return path


def verify_weights(root):
    index = json.loads((root / 'index.json').read_text())
    for spec in (*index['shards'], index['dronevehicle'], index['source_initial']):
        yield verified_file(root, spec)


def load_model(root, dataset, device, options, source_weights=None):
    index = json.loads((root / 'index.json').read_text())
    state = {}
    for spec in index['shards']:
        shard = load_file(verified_file(root, spec))
        if state.keys() & shard.keys():
            raise ValueError(f"Repeated tensor in {spec['file']}")
        state.update(shard)
    if dataset == 'dronevehicle':
        patch = load_file(verified_file(root, index['dronevehicle']))
        if patch.keys() - state.keys():
            raise ValueError('Unexpected tensor in the DroneVehicle checkpoint.')
        state.update(patch)
    if source_weights is not None:
        patch = load_file(source_weights)
        if patch.keys() != {key for key in state if '.source_logit.' in key}:
            raise ValueError('Source router checkpoint does not contain the six MACF routers.')
        state.update(patch)

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False

    model = MACF(options)
    model.load_state_dict(state, strict=True, assign=True)
    model = model.to(device).eval().requires_grad_(False)
    if device.type == 'cpu':
        model.float()
    return model
