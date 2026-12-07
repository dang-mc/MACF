"""Refit the Source routers on the fixed DroneVehicle training split."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
from safetensors.torch import save_file
import torch
from torch.nn import functional as F
from transformers.loss.loss_rt_detr import RTDetrLoss

from .checkpoints import load_model, verified_file
from .datasets import Pair, annotations, images
from .inference import prepare
from .model import FusionOptions, corners
from .settings import CONFIG_ROOT

SEED, BATCH_SIZE, STEPS = 812704, 4, 320


class StableAtan2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y, x):
        ctx.save_for_backward(y, x)
        return torch.atan2(y, x)

    @staticmethod
    def backward(ctx, upstream):
        y, x = ctx.saved_tensors
        yd, xd, g = y.double(), x.double(), upstream.double()
        radius2 = xd.square() + yd.square()
        zero = radius2 == 0
        denominator = radius2.masked_fill(zero, 1.)
        gy = (g * xd / denominator).masked_fill(zero, 0.)
        gx = (-g * yd / denominator).masked_fill(zero, 0.)
        return gy.to(y.dtype), gx.to(x.dtype)


def stable_atan2(y, x):
    return StableAtan2.apply(y, x)



def cross(a,b):
    return a[...,0]*b[...,1]-a[...,1]*b[...,0]


def polygon_area(points):
    centered = points-points.mean(-2,keepdim=True)
    return .5*cross(centered,centered.roll(-1,-2)).sum(-1).abs()


def inside(points,polygon):
    edges = polygon.roll(-1,-2)-polygon
    signs = cross(edges[...,None,:,:],points[..., :,None,:]-polygon[...,None,:,:])
    return (signs>=-1e-7).all(-1) | (signs<=1e-7).all(-1)


def rotated_iou(a,b):
    """Exact convex-quadrilateral IoU with piecewise gradients for selected vertices."""
    orig = b.mean(-2,keepdim=True)
    scale = polygon_area(b).detach().clamp_min(1e-12).sqrt()[...,None,None]
    a,b = (a-orig)/scale,(b-orig)/scale
    da,db = a.roll(-1,-2)-a,b.roll(-1,-2)-b
    delta = b[...,None,:,:]-a[..., :,None,:]
    denom = cross(da[..., :,None,:],db[...,None,:,:])
    parallel = denom.abs()<=1e-9
    denom = torch.where(parallel,1.,denom)
    t = cross(delta,db[...,None,:,:])/denom
    u = cross(delta,da[..., :,None,:])/denom
    valid = (~parallel)&(t>=0)&(t<=1)&(u>=0)&(u<=1)
    intersection = a[..., :,None,:]+torch.where(valid,t,0.)[...,None]*da[..., :,None,:]
    points = torch.cat((a,b,intersection.flatten(-3,-2)),dim=-2)
    good = torch.cat((inside(a,b),inside(b,a),valid.flatten(-2,-1)),dim=-1)
    num = good.sum(-1)
    center = (points*good[...,None]).sum(-2)/num.clamp_min(1)[...,None]
    local = points-center[...,None,:]
    angle = torch.atan2(local[...,1].detach(),local[...,0].detach())
    order = torch.where(good,angle,5.).argsort(dim=-1,stable=True)
    local = local.gather(-2,order[...,None].expand(*order.shape,2))
    idx = torch.arange(order.shape[-1],device=a.device)
    follow = torch.where(idx+1<num[...,None],idx+1,0)
    next_point = local.gather(-2,follow[...,None].expand(*follow.shape,2))
    overlap = .5*(cross(local,next_point)*(idx<num[...,None])).sum(-1).abs()
    area_a,area_b = polygon_area(a),polygon_area(b)
    overlap = overlap.minimum(area_a.minimum(area_b))
    return overlap/((area_a+area_b-overlap).clamp_min(1e-9))


def corner_distance(prediction, target):
    variants = torch.stack(
        [torch.roll(target, k, -2) for k in range(4)] +
        [torch.roll(target.flip(-2), k, -2) for k in range(4)], dim=1)
    return (prediction[:, None] - variants).abs().mean((-1, -2)).min(1).values


def build_targets(objects, width, height):
    boxes, rectangle, projected, categories = [], [], [], []
    scale = np.asarray([640 / width, 640 / height], dtype=np.float32)
    size = np.asarray([width, height], dtype=np.float32)
    for row in objects:
        if row['difficult']:
            continue
        polygon = np.asarray(row['polygon'], dtype=np.float32)
        resized = polygon * scale
        lo, hi = resized.min(0) / 640, resized.max(0) / 640
        rect = cv2.minAreaRect(resized)
        if min(rect[1]) <= 0:
            raise ValueError('Degenerate source box.')
        corners_ = cv2.boxPoints(rect) / 640
        boxes.append(np.r_[(lo + hi) / 2, hi - lo])
        rectangle.append(corners_)
        projected.append(polygon / size if len(polygon) == 4 else corners_)
        categories.append(row['category_id'])
    return {
        'class_labels': torch.tensor(categories, dtype=torch.long),
        'boxes': torch.tensor(np.asarray(boxes, np.float32).reshape(-1, 4)),
        'corners': torch.tensor(np.asarray(rectangle, np.float32).reshape(-1, 4, 2)),
        'projected': torch.tensor(np.asarray(projected, np.float32).reshape(-1, 4, 2)),
    }


def stable_truth(row):
    exact, rectangle = row['projected'], row['corners']
    edges = exact.roll(-1, 1) - exact
    turns = cross(edges, edges.roll(-1, 1))
    convex = (turns > 0).all(1) | (turns < 0).all(1)
    return torch.where(convex[:, None, None], exact, rectangle)


def objective(model, pixels, targets, criterion):
    with torch.autocast(pixels.device.type, dtype=torch.bfloat16):
        result = model.native(pixels)
        delta = model.oriented[-1](result.intermediate_hidden_states[:, -1]).float()
    refs = result.intermediate_reference_points[:, -1].float()
    logits = result.logits.float()
    center = (refs.clamp(1e-6, 1 - 1e-6).logit() + delta[..., :4]).sigmoid()
    polygons = corners(center, .5 * stable_atan2(delta[..., 4], delta[..., 5]))
    labels = [{key: row[key].to(pixels.device) for key in ('class_labels', 'boxes')} for row in targets]
    predictions = dict(logits=logits, pred_boxes=refs)
    assignment = criterion.matcher(predictions, labels)
    count = max(1, sum(len(row['class_labels']) for row in labels))
    native = criterion.loss_labels_vfl(predictions, labels, assignment, count)
    native.update(criterion.loss_boxes(predictions, labels, assignment, count))
    native = sum(criterion.weight_dict[k] * value for k, value in native.items())
    localization = []
    quality = torch.zeros_like(logits)
    for i, ((query, obj), target, label) in enumerate(zip(assignment, targets, labels, strict=True)):
        if not len(query):
            continue
        query, obj = query.to(pixels.device), obj.to(pixels.device)
        truth = stable_truth({key: target[key].to(pixels.device) for key in ('corners','projected')})[obj]
        matched = polygons[i, query]
        iou = rotated_iou(matched, truth)
        size = (truth.amax(1) - truth.amin(1)).prod(-1).sqrt().clamp_min(.009)
        corner = corner_distance(matched, truth) / size
        localization.append(1 - iou + .35 * F.relu(.75 - iou) + .22 * corner.clamp(max=3.))
        quality[i, query, label['class_labels'][obj]] = iou.detach().clamp(.18, 1.)
    if not localization:
        return native
    confidence = logits.detach().sigmoid()
    weight = torch.where(quality > 0, .55 + quality, .012 + .55 * confidence.square())
    quality_loss = (F.binary_cross_entropy_with_logits(logits, quality, reduction='none') * weight).sum()
    quality_loss = quality_loss / (quality > 0).sum()
    return .20 * native + 1.60 * torch.cat(localization).mean() + .55 * quality_loss


def source_pairs(dataset_root, steps):
    split = dataset_root / 'train'
    rgb, ir = (images(split / name) for name in ('trainimg', 'trainimgr'))
    ids = json.loads((CONFIG_ROOT / 'source-fit.json').read_text())
    pairs = []
    for image_id in ids[:steps * BATCH_SIZE]:
        stem = image_id.rsplit('/', 1)[-1]
        if stem not in rgb or stem not in ir:
            raise ValueError(f'Missing source training image pair: {image_id}')
        pairs.append(Pair(image_id, rgb[stem], ir[stem], split / 'trainlabelr' / f'{stem}.xml'))
    return pairs


def prepare_source(pair):
    pixels, (width,height) = prepare(pair)
    return pixels, build_targets(annotations(pair, 'dronevehicle'), width, height)


def save_weights(output, params):
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        save_file({name: value.cpu() for name, value in params.items()}, str(temp), metadata={'model': 'MACF'})
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)


def fit(dataset_root, weights, device, output, steps):
    device = torch.device(device)
    if device.type != 'cuda' or torch.cuda.get_device_capability(device)[0] < 8:
        raise ValueError('Training requires CUDA with native BF16 support.')
    if not 1 <= steps <= STEPS:
        raise ValueError(f'--steps must be between 1 and {STEPS}.')
    cv2.setNumThreads(1)
    torch.manual_seed(SEED)
    pairs = source_pairs(dataset_root, steps)
    spec = json.loads((weights / 'index.json').read_text())['source_initial']
    config = json.loads((CONFIG_ROOT / 'paper.json').read_text())
    config.pop('batch_size')
    options = FusionOptions(**config)
    model = load_model(weights, 'dronevehicle', device, options, verified_file(weights, spec))
    params = {key: value.requires_grad_(True) for key, value in model.named_parameters() if '.source_logit.' in key}
    ema = {key: value.detach().clone() for key, value in params.items()}
    optimizer = torch.optim.AdamW(params.values(), lr=.008, weight_decay=1e-4)
    criterion = RTDetrLoss(model.detector.config).to(device)
    with ThreadPoolExecutor(max_workers=8) as workers:
        for step in range(steps):
            batch = pairs[step*BATCH_SIZE:(step+1)*BATCH_SIZE]
            pixels, targets = zip(*workers.map(prepare_source, batch), strict=True)
            optimizer.zero_grad(set_to_none=True)
            optimizer.param_groups[0]['lr'] = .008 * min(1., (step+1)/16) * (1.-.70*step/STEPS)
            loss = objective(model, torch.stack(pixels).to(device), targets, criterion)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params.values(), 1., error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                for key, param in params.items():
                    ema[key].lerp_(param, .045)
            if step == 0 or (step+1) % 40 == 0 or step+1 == steps:
                print(f'{step+1}/{steps} loss={loss.detach().item():.4f}', flush=True)
    save_weights(output, ema)
