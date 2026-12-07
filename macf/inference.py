"""Run MACF on image pairs without opening ground-truth annotations."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image
import torch

from .checkpoints import load_model
from .settings import CANDIDATES, SCORE_FLOOR


def resize(image):
    array = np.asarray(image.resize((640, 640), Image.Resampling.BILINEAR)).copy()
    return torch.from_numpy(array.transpose(2, 0, 1)).float() / 255


def prepare(pair):
    with Image.open(pair.rgb) as rgb, Image.open(pair.ir) as ir:
        if rgb.size != ir.size:
            raise ValueError(f'{pair.id}: RGB and IR dimensions differ.')
        return torch.cat((resize(rgb.convert('RGB')), resize(ir.convert('RGB')))), rgb.size


def decode(outputs, sizes):
    prob = outputs['logits'].float().sigmoid()
    scores, index = prob.flatten(1).topk(CANDIDATES, dim=1)
    classes = prob.shape[-1]
    polygons = torch.take_along_dim(outputs['polygons'].float(), index[..., None, None] // classes, dim=1)
    for categories, boxes, probability, size in zip((index % classes).cpu().numpy(),
                                                    polygons.cpu().numpy(), scores.cpu().numpy(),
                                                    sizes, strict=True):
        keep = probability >= SCORE_FLOOR
        boxes = boxes[keep].astype(np.float64) * size
        yield [dict(category_id=category, polygon=polygon, score=score) for category, polygon, score in zip(
            categories[keep].tolist(), boxes.tolist(), probability[keep].tolist(), strict=True)]


def predict(pairs, dataset, weights, device, options, batch_size, source_weights=None):
    device = torch.device(device)
    if device.type not in ('cpu', 'cuda'):
        raise ValueError('Device must be cpu, cuda, or cuda:N.')
    if device.type == 'cuda':
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(device)[0] < 8:
            raise ValueError('Paper evaluation requires a CUDA device with native BF16 support.')
    model = load_model(weights, dataset, device, options, source_weights)
    with ThreadPoolExecutor(max_workers=min(8, batch_size)) as workers, torch.inference_mode():
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start:start+batch_size]
            pixels, sizes = zip(*workers.map(prepare, batch), strict=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type=='cuda'):
                output = model(torch.stack(pixels).to(device))
            for pair, detections in zip(batch, decode(output, sizes), strict=True):
                yield dict(id=pair.id, detections=detections)
