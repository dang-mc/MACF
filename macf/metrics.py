"""VOC 2007 11-point AP with exact oriented-polygon IoU."""

import json

import numpy as np
import shapely as sh

from .datasets import annotations, split
from .settings import CATEGORIES, SCORE_FLOOR

THRESHOLDS = np.arange(50, 100, 5) / 100
EVENT = np.dtype([('score', 'f8'), ('tp', 'u2'), ('ignored', 'u2')])


def geometry(rows):
    coords = [row['polygon'] for row in rows]
    vertices = max(map(len, coords))
    coords = [list(poly) + [poly[-1]] * (vertices - len(poly)) for poly in coords]
    polygons = sh.polygons(np.asarray(coords, dtype=np.float64))
    return polygons, sh.area(polygons), sh.bounds(polygons)


def matches(predictions, ground_truth):
    pred, pa, pb = geometry(predictions)
    truth, ta, tb = geometry(ground_truth)
    # An upper bound from the intersecting envelopes prunes pairs below IoU 0.50.
    span = np.maximum(0, np.minimum(pb[:, None, 2:], tb[None, :, 2:])
                      - np.maximum(pb[:, None, :2], tb[None, :, :2]))
    pi, ti = np.nonzero(span.prod(axis=2) >= (pa[:, None] + ta[None, :]) / 3 - 1e-8)
    intersection = sh.area(sh.intersection(pred[pi], truth[ti]))
    iou = intersection / (pa[pi] + ta[ti] - intersection)
    best = np.zeros(len(predictions))
    index = np.full(len(predictions), len(ground_truth))
    np.maximum.at(best, pi, iou)
    equal = iou == best[pi]
    np.minimum.at(index, pi[equal], ti[equal])
    return best, index


def image_events(predictions, ground_truth):
    result = np.zeros(len(predictions), dtype=EVENT)
    result['score'] = [row['score'] for row in predictions]
    if not predictions or not ground_truth:
        return result
    overlap, indices = matches(predictions, ground_truth)
    difficult = np.asarray([row['difficult'] for row in ground_truth], dtype=bool)
    for j, threshold in enumerate(THRESHOLDS):
        passed = np.flatnonzero(overlap >= threshold)
        ignored = difficult[indices[passed]]
        result['ignored'][passed[ignored]] |= 1 << j
        active = passed[~ignored]
        first = np.unique(indices[active], return_index=True)[1]
        result['tp'][active[first]] |= 1 << j
    return result


def average_precision(events, objects, threshold_index):
    mask = 1 << threshold_index
    kept = events[(events['ignored'] & mask) == 0]
    if not len(kept):
        return 0.0
    tp = np.cumsum((kept['tp'] & mask) != 0, dtype=np.int64)
    precision = tp / np.arange(1, len(tp) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    positions = np.searchsorted(tp / objects, np.arange(11) / 10)
    return sum(float(envelope[i]) if i < len(envelope) else 0.0 for i in positions) / 11


class Evaluation:
    def __init__(self):
        self.counts = np.zeros(len(CATEGORIES), dtype=np.int64)
        self.events = [[] for _ in CATEGORIES]
        self.pairs = 0

    def add(self, predictions, ground_truth):
        self.pairs += 1
        for i, history in enumerate(self.events):
            rows = [row for row in predictions if row['category_id'] == i]
            truth = [row for row in ground_truth if row['category_id'] == i]
            self.counts[i] += sum(not row['difficult'] for row in truth)
            history.append(image_events(rows, truth))

    def report(self):
        metrics = {}
        for name, count, history in zip(CATEGORIES, self.counts, self.events, strict=True):
            if not count:
                continue
            events = np.concatenate(history)
            events = events[np.argsort(-events['score'], kind='stable')]
            ap = [average_precision(events, count, i) for i in range(len(THRESHOLDS))]
            metrics[name] = np.asarray([np.mean(ap), ap[0], ap[5]]) * 100
        metric = ('AP', 'AP50', 'AP75')
        return {
            'pairs': self.pairs, 'objects': int(self.counts.sum()),
            'metrics': dict(zip(metric, np.mean(list(metrics.values()), axis=0), strict=True))
            if metrics else None,
            'per_class': {name: dict(zip(metric, scores, strict=True))
                          for name, scores in metrics.items()},
        }


def evaluate(pairs, dataset, predictions_path):
    record = split(dataset)
    membership = dict(zip(record['ids'], record['membership'], strict=True))
    evaluations = {name: Evaluation() for name in ('All', *record['groups'])}
    with predictions_path.open(encoding='utf-8') as predictions:
        for pair, line in zip(pairs, predictions, strict=True):
            record = json.loads(line)
            if record['id'] != pair.id:
                raise ValueError(f'Expected prediction {pair.id!r}, found {record["id"]!r}')
            rows = sorted((r for r in record['detections'] if r['score'] >= SCORE_FLOOR),
                          key=lambda r: -r['score'])
            truth = annotations(pair, dataset)
            evaluations['All'].add(rows, truth)
            evaluations[membership[pair.id]].add(rows, truth)
    reports = {name: obj.report() for name, obj in evaluations.items()}
    groups = [report for name, report in reports.items() if name != 'All']
    if all(group['metrics'] is not None for group in groups):
        keys = groups[0]['metrics']
        reports['Condition mean'] = {
            'pairs': len(pairs),
            'metrics': {key: float(np.mean([group['metrics'][key] for group in groups]))
                        for key in keys},
        }
        reports['Weighted mean'] = {
            'pairs': len(pairs),
            'metrics': {key: sum(group['pairs'] * group['metrics'][key] for group in groups) / len(pairs)
                        for key in keys},
        }
    return reports
