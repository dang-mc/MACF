"""Frozen RT-DETRv2 R50vd detector for the paired oriented-box baselines."""

import copy
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import RTDetrV2Config, RTDetrV2ForObjectDetection
from transformers.loss.loss_rt_detr import RTDetrHungarianMatcher

from macf.settings import CANDIDATES, CATEGORIES

COCO_ROWS = [2, 7, 7, 5, 2]


def corners(b, a):
    u = torch.stack([a.cos(), a.sin()], -1) * b[..., 2:3] / 2
    v = torch.stack([-a.sin(), a.cos()], -1) * b[..., 3:4] / 2
    return b[..., :2].unsqueeze(-2) + torch.stack([u + v, u - v, -u - v, -u + v], -2)


def corner_distance(a, b):
    variants = torch.stack([torch.roll(b, k, -2) for k in range(4)] + [torch.roll(b.flip(-2), k, -2) for k in range(4)], 1)
    return (a[:, None] - variants).abs().mean((-1, -2)).min(1).values


def gaussian_distance(a, b):
    """Gaussian-rectangle Hellinger surrogate, not exact polygon IoU."""

    def stats(p):
        e = p[:, 1] - p[:, 0]
        f = p[:, 2] - p[:, 1]
        xx = (e[:, 0].square() + f[:, 0].square()) / 12 + 1e-09
        yy = (e[:, 1].square() + f[:, 1].square()) / 12 + 1e-09
        xy = (e[:, 0] * e[:, 1] + f[:, 0] * f[:, 1]) / 12
        return (p.mean(1), xx, yy, xy)
    (ca, ax, ay, az) = stats(a)
    (cb, bx, by, bz) = stats(b)
    x = (ax + bx) / 2
    y = (ay + by) / 2
    z = (az + bz) / 2
    det = (x * y - z * z).clamp_min(1e-18)
    d = ca - cb
    quad = (y * d[:, 0].square() + x * d[:, 1].square() - 2 * z * d[:, 0] * d[:, 1]) / det
    ratio = det / torch.sqrt((ax * ay - az.square()).clamp_min(1e-18) * (bx * by - bz.square()).clamp_min(1e-18))
    bc = (0.125 * quad + 0.5 * ratio.clamp_min(1e-12).log()).clamp(0, 80)
    return (1 - (-bc).exp() + 1e-07).sqrt() - math.sqrt(1e-07)


class PairedStem(nn.Module):

    def __init__(self, stem):
        super().__init__()
        self.rgb = copy.deepcopy(stem)
        self.ir = copy.deepcopy(stem)

    def forward(self, x):
        return (self.rgb(x[:, :3]) + self.ir(x[:, 3:])) * 0.5


class OrientedRTDETR(nn.Module):

    def __init__(self, mode, pretrained=None):
        super().__init__()
        if mode not in ('rgb', 'ir', 'fusion'):
            raise ValueError(f'Unknown modality {mode!r}')
        self.mode = mode
        if pretrained is None:
            cfg = RTDetrV2Config.from_json_file(str(Path(__file__).with_name('rtdetrv2-r50vd.json')))
            self.detector = RTDetrV2ForObjectDetection(cfg)
        else:
            self.detector = RTDetrV2ForObjectDetection.from_pretrained(str(pretrained))
        base = self.detector
        cfg = base.config
        cfg.id2label = dict(enumerate(CATEGORIES))
        cfg.label2id = {v: k for (k, v) in cfg.id2label.items()}
        cfg.num_denoising = 0
        base.model.config = cfg
        old = base.class_embed
        new = nn.ModuleList()
        for h in old:
            z = nn.Linear(256, 5)
            with torch.no_grad():
                z.weight.copy_(h.weight[COCO_ROWS])
                z.bias.copy_(h.bias[COCO_ROWS])
            new.append(z)
        base.class_embed = new
        base.model.decoder.class_embed = new
        old = base.model.enc_score_head
        z = nn.Linear(256, 5)
        with torch.no_grad():
            z.weight.copy_(old.weight[COCO_ROWS])
            z.bias.copy_(old.bias[COCO_ROWS])
        base.model.enc_score_head = z
        if hasattr(base.model, 'denoising_class_embed'):
            del base.model.denoising_class_embed
        base.requires_grad_(True)
        if mode == 'fusion':
            for (name, m) in list(base.named_modules()):
                if isinstance(m, nn.Conv2d):
                    (path, _, attr) = name.rpartition('.')
                    setattr(base.get_submodule(path), attr, PairedStem(m))
                    break
            base.model.backbone.model.embedder.num_channels = 6
        self.oriented = nn.ModuleList([nn.Linear(256, 6) for _ in range(cfg.decoder_layers)])
        for h in self.oriented:
            nn.init.zeros_(h.weight)
            nn.init.zeros_(h.bias)
            h.bias.data[-1] = 1
        self.matcher = RTDetrHungarianMatcher(cfg)

    def forward(self, pixels, targets=None):
        labels = [{'class_labels': t['class_labels'], 'boxes': t['boxes']} for t in targets] if targets is not None else None
        out = self.detector(pixel_values=pixels, labels=labels, return_dict=True)
        polys = []
        for (j, h) in enumerate(self.oriented):
            d = h(out.intermediate_hidden_states[:, j]).float()
            b = torch.sigmoid(torch.logit(out.intermediate_reference_points[:, j].float().clamp(1e-06, 1 - 1e-06)) + d[..., :4])
            a = 0.5 * torch.atan2(d[..., 4], d[..., 5])
            polys.append(corners(b, a))
        extra = out.logits.sum() * 0
        gaussian = extra
        if targets is not None:
            for (j, poly) in enumerate(polys):
                match = self.matcher({'logits': out.intermediate_logits[:, j].float(), 'pred_boxes': out.intermediate_reference_points[:, j].float()}, labels)
                terms = []
                gterms = []
                for (k, (src, dst)) in enumerate(match):
                    if len(src):
                        pred = poly[k, src.to(poly.device)]
                        truth = targets[k]['corners'][dst.to(poly.device)]
                        terms.append(corner_distance(pred, truth))
                        gterms.append(gaussian_distance(pred, truth))
                if terms:
                    extra = extra + torch.cat(terms).mean() / len(polys)
                    gaussian = gaussian + torch.cat(gterms).mean() / len(polys)
        return dict(logits=out.logits, polygons=polys[-1], query_features=out.last_hidden_state, loss=out.loss + 5 * extra + 2 * gaussian if targets is not None else None, native_loss=out.loss, oriented_loss=extra, gaussian_loss=gaussian)


def decode_batch(output, sizes, limit=CANDIDATES):
    probabilities = output['logits'].float().sigmoid()
    (scores, indices) = probabilities.flatten(1).topk(limit, dim=1)
    rows = []
    polygons = output['polygons'].float().cpu().numpy()
    probs = probabilities.cpu().numpy()
    for (z, (ps, js)) in enumerate(zip(scores.cpu().tolist(), indices.cpu().tolist())):
        (w, h) = sizes[z]
        coords = (polygons[z] * np.array([w, h])).tolist()
        classes = probs[z].tolist()
        answer = []
        for (p, index) in zip(ps, js):
            if p >= 0.001:
                (query, cls) = divmod(index, 5)
                answer.append(dict(score=p, raw_score=p, category_id=cls, query_id=query, polygon=coords[query], class_sigmoid=classes[query]))
        rows.append(answer)
    return rows
