"""Read official test layouts. Only the evaluation command opens annotations."""

from dataclasses import dataclass
from functools import lru_cache
import json
from math import cos, sin
from pathlib import Path
import re
from xml.etree import ElementTree

import cv2
import numpy as np
from PIL import Image
import shapely as sh

from .settings import CATEGORIES, CONFIG_ROOT


@dataclass(frozen=True)
class Pair:
    id: str
    rgb: Path
    ir: Path
    annotation: Path | None = None


LAYOUTS = {
    'dronevehicle': ('testimg', 'testimgr', 'testlabelr', 8980),
    'atr-umod': ('images', 'images_ir', 'labels_ir', 1503),
    'drtv30k': ('rgb/images', 't/images', 't/xml', 8150),
}
IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png'}
CATEGORY_IDS = {name: i for i, name in enumerate(CATEGORIES)}
CATEGORY_IDS['feright_car'] = CATEGORY_IDS['freight_car']
CATEGORY_IDS['feright'] = CATEGORY_IDS['freight_car']
CORNER_SIGNS = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])


def images(root):
    if not root.is_dir():
        raise FileNotFoundError(f'Image directory is missing: {root}')
    found = {}
    for path in root.iterdir():
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            if path.stem in found:
                raise ValueError(f'Duplicate image {path.stem!r} in {root}')
            found[path.stem] = path
    return found


def benchmark_pairs(root, dataset, limit=None):
    rgb_dir, ir_dir, labels, expected = LAYOUTS[dataset]
    test = Path(root) / 'test'
    rgb = images(test / rgb_dir)
    ir = images(test / ir_dir)
    if rgb.keys() != ir.keys() or len(rgb) != expected:
        raise ValueError(f'{dataset} requires {expected} pairs with matching stems. '
                         f'Found {len(rgb)} RGB and {len(ir)} IR images in {test}.')
    ids = split(dataset)['ids']
    expected_stems = {image_id.rsplit('/', 1)[-1] for image_id in ids}
    if rgb.keys() != expected_stems:
        missing = sorted(expected_stems - rgb.keys())
        raise ValueError(f'{dataset} does not match the paper test IDs. Missing examples: {missing[:3]}')
    pairs = []
    for image_id in ids[:limit]:
        stem = image_id.rsplit('/', 1)[-1]
        pairs.append(Pair(image_id, rgb[stem], ir[stem], test / labels / f'{stem}.xml'))
    return pairs


@lru_cache(maxsize=1)
def split_index():
    return json.loads((CONFIG_ROOT / 'test-splits.json').read_text())


def split(dataset):
    return split_index()[dataset]


def _number(node, name):
    number = float(node.findtext(name))
    if not np.isfinite(number):
        raise ValueError(f'Nonfinite coordinate {name}')
    return number


def _cross(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _repair_dronevehicle(points):
    # Preserve nonrectangular polygons and repair malformed vertex order as in the paper.
    points = [point for i, point in enumerate(points) if i == 0 or point != points[i - 1]]
    if len(points) > 1 and points[-1] == points[0]:
        points.pop()
    while len(points) > 3:
        redundant = next((i for i in range(len(points))
                          if _cross(points[i - 1], points[i], points[(i + 1) % len(points)]) == 0), None)
        if redundant is None:
            break
        points.pop(redundant)
    if len(points) < 3:
        return None
    polygon = sh.Polygon(points)
    if not polygon.is_valid:
        hull = cv2.convexHull(np.asarray(points, dtype=np.float32)).reshape(-1, 2)
        if len(points) != 4 or len(hull) != 4 or cv2.contourArea(hull) <= 0:
            return None
        return hull.astype(float).tolist()
    return points if polygon.area > 0 else None


def _polygon(obj, dataset):
    if dataset == 'drtv30k':
        box = obj.find('robndbox')
        cx, cy, w, h, angle = (_number(box, key) for key in ('cx', 'cy', 'w', 'h', 'angle'))
        if min(w, h) <= 0:
            return None
        rotation = np.array([[cos(angle), sin(angle)], [-sin(angle), cos(angle)]])
        return ((CORNER_SIGNS * [w / 2, h / 2]) @ rotation + [cx, cy]).tolist()
    polygon = obj.find('polygon')
    if polygon is None:
        if dataset == "dronevehicle" and obj.find("bndbox") is None:
            return None
        box = obj.find('bndbox')
        x0, y0, x1, y1 = (_number(box, key) for key in ('xmin', 'ymin', 'xmax', 'ymax'))
        points = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    else:
        indices = sorted(int(node.tag[1:]) for node in polygon if re.fullmatch(r'x\d+', node.tag))
        points = [[_number(polygon, f'x{i}'), _number(polygon, f'y{i}')] for i in indices]
    return _repair_dronevehicle(points) if dataset == 'dronevehicle' else points


def annotations(pair, dataset):
    document = ElementTree.parse(pair.annotation).getroot()
    rows = []
    for obj in document.findall('object'):
        name = obj.findtext('name', '').strip().casefold().replace(' ', '_')
        if name not in CATEGORY_IDS:
            continue
        polygon = _polygon(obj, dataset)
        if polygon is not None:
            rows.append(dict(polygon=polygon, category_id=CATEGORY_IDS[name],
                             difficult=int(obj.findtext('difficult', '0')) != 0))
    return rows
