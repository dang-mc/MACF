"""Verify and load the separately distributed frozen weight tensors."""

import hashlib
import json
from pathlib import Path

from safetensors import safe_open

class WeightStore:
    def __init__(self, root):
        self.root = Path(root)
        self.manifest = json.loads(Path(__file__).with_name('weights.json').read_text(encoding='utf-8'))
        self.verified = set()

    def verify(self, filename):
        path = self.root / filename
        spec = self.manifest[filename]
        if filename not in self.verified:
            if not path.is_file():
                raise FileNotFoundError(f'{path} is missing. See the weight setup in README.md.')
            digest = hashlib.sha256()
            with path.open('rb') as file:
                for chunk in iter(lambda: file.read(8 * 1024 * 1024), b''):
                    digest.update(chunk)
            if path.stat().st_size != spec['bytes'] or digest.hexdigest() != spec['sha256']:
                raise ValueError(f'Frozen weight checksum mismatch: {path}')
            self.verified.add(filename)
        return path

    def load(self, name):
        path = self.verify(f'{name}.safetensors')
        with safe_open(path, framework='pt', device='cpu') as file:
            tensors = {key: file.get_tensor(key) for key in file.keys()}
            parameters = json.loads(file.metadata().get('parameters', '{}'))
        return tensors, parameters

    def load_detector(self, name, model, device):
        weights, _ = self.load(name)
        model.load_state_dict(weights, strict=True)
        return model.eval().requires_grad_(False).to(device)
