"""Run the official single-modality sources and the common-backbone baselines."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image
import torch

from macf.inference import prepare
from macf.settings import SCORE_FLOOR

SOURCE_MODEL = 'PekingU/rtdetr_v2_r50vd'
SOURCE_REVISION = '282494075698cab9faa1096ae26856890030c817'
SOURCE_METHODS = ('source-rgb', 'source-ir')
ADAPTERS = {
    'c2former': 'C2Former-RTDETRv2-adapted',
    'calnet': 'CALNet-RTDETRv2-adapted',
    'e2e-mfd': 'E2E-MFD-RTDETRv2-adapted',
    'm2d-lif': 'M2D-LIF-RTDETRv2-adapted',
}
METHODS = (*SOURCE_METHODS, 'early-fusion', *ADAPTERS)


class NativeSource:
    def __init__(self, method, device, checkpoint):
        from transformers import RTDetrImageProcessor, RTDetrV2ForObjectDetection

        location = checkpoint or SOURCE_MODEL
        options = {} if checkpoint else {'revision': SOURCE_REVISION}
        self.processor = RTDetrImageProcessor.from_pretrained(location, **options)
        self.model, loading = RTDetrV2ForObjectDetection.from_pretrained(
            location, output_loading_info=True, **options)
        if any(loading.values()) or self.model.config.num_labels != 80:
            raise ValueError('Source requires the official 80-class RT-DETRv2 checkpoint.')
        mapping = {'car': 0, 'truck': 1, 'bus': 3}
        self.categories = {int(key): mapping[label]
                           for key, label in self.model.config.id2label.items() if label in mapping}
        if set(self.categories.values()) != set(mapping.values()):
            raise ValueError('Source checkpoint does not contain the expected COCO categories.')
        self.model = self.model.to(device).eval().requires_grad_(False)
        self.device = device
        self.thermal = method == 'source-ir'

    def prepare(self, pair):
        with Image.open(pair.ir if self.thermal else pair.rgb) as image:
            size = image.height, image.width
            image = image.convert('L').convert('RGB') if self.thermal else image.convert('RGB')
        pixels = self.processor(images=image, return_tensors='pt')['pixel_values'][0]
        return pixels, size

    def __call__(self, images, sizes):
        outputs = self.model(pixel_values=torch.stack(images).to(self.device))
        predictions = self.processor.post_process_object_detection(
            outputs, threshold=0, target_sizes=torch.tensor(sizes),
            use_focal_loss=self.model.config.use_focal_loss)
        for prediction in predictions:
            rows = []
            for label, box, score in zip(prediction['labels'].tolist(),
                                         prediction['boxes'].tolist(),
                                         prediction['scores'].tolist(), strict=True):
                if label in self.categories and score >= SCORE_FLOOR:
                    x0, y0, x1, y1 = box
                    rows.append(dict(category_id=self.categories[label], score=score,
                                     polygon=[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]))
            yield rows


def calibrate(rows, state):
    scores = np.asarray([row['score'] for row in rows], dtype=np.float64)
    classes = np.asarray([row['category_id'] for row in rows], dtype=np.int64)
    if state:
        for transform in ('base_calibration', 'score_fit_calibration', 'final_calibration'):
            parameters = state[transform]
            ab = np.asarray([parameters[str(k)] for k in range(5)], np.float64)[classes]
            p = np.clip(scores, 1e-6, 1 - 1e-6)
            scores = 1 / (1 + np.exp(-np.clip(ab[:, 0] * np.log(p / (1 - p)) + ab[:, 1], -40, 40)))
    result = [dict(category_id=row['category_id'], polygon=row['polygon'], score=float(score))
              for row, score in zip(rows, scores, strict=True) if score >= SCORE_FLOOR]
    return sorted(result, key=lambda row: -row['score'])


class PairedBaseline:
    prepare = staticmethod(prepare)

    def __init__(self, method, device, weights_dir):
        from .checkpoints import WeightStore
        from .model import OrientedRTDETR

        weights = WeightStore(weights_dir)
        if method in ADAPTERS:
            from .adapters import AdaptedDetector

            _, self.calibration = weights.load(f'{method}-score')
            model = AdaptedDetector(ADAPTERS[method])
        else:
            self.calibration = {}
            model = OrientedRTDETR('fusion')
        self.model = weights.load_detector(method, model, device)
        self.device = device

    def __call__(self, images, sizes):
        from .model import decode_batch

        pixels = torch.stack(images).to(self.device)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == 'cuda'):
            predictions = decode_batch(self.model(pixels), sizes)
        if hasattr(self.model, 'clear_features'):
            self.model.clear_features()
        return [calibrate(rows, self.calibration) for rows in predictions]


def predict(pairs, method, device, batch_size, weights_dir, source_checkpoint):
    device = torch.device(device)
    if device.type not in ('cpu', 'cuda') or (device.type == 'cuda' and not torch.cuda.is_available()):
        raise ValueError('Select a CUDA device or use --device cpu.')
    torch.set_num_threads(2 if method in SOURCE_METHODS else 1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    if method in SOURCE_METHODS:
        model = NativeSource(method, device, source_checkpoint)
    else:
        model = PairedBaseline(method, device, weights_dir)
    with ThreadPoolExecutor(max_workers=min(4, batch_size)) as workers, torch.inference_mode():
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start:start + batch_size]
            images, sizes = zip(*workers.map(model.prepare, batch), strict=True)
            for pair, detections in zip(batch, model(images, sizes), strict=True):
                yield dict(id=pair.id, detections=detections)
