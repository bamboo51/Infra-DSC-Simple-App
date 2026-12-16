import os
import sys
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import onnxruntime as ort
from PIL import Image

SIZE = 512
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
COLORS = {1: (255, 0, 0), 2: (0, 0, 255)}  # 1 = crack (red), 2 = pothole (blue)


def resource_path(*parts):
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, *parts)


def overlay(img, mask, colors, alpha=0.5):
    out = np.asarray(img).astype(np.float32)
    for cls, color in colors.items():
        m = mask == cls
        out[m] = (1 - alpha) * out[m] + alpha * np.asarray(color)
    return Image.fromarray(out.astype(np.uint8))


class Segmenter:
    """Any ONNX semantic segmentation model: RGB image in, class id per pixel out."""

    def __init__(self, path, size=(512, 512), mean=IMAGENET_MEAN, std=IMAGENET_STD):
        self.path, self.size, self.mean, self.std = path, size, mean, std
        self._session = None

    @property
    def session(self):
        if self._session is None:
            self._session = ort.InferenceSession(self.path)
        return self._session

    def predict(self, img):
        x = np.asarray(img.resize((SIZE, SIZE)), dtype=np.float32) / 255.0
        x = (x - self.mean) / self.std
        x = x.transpose(2, 0, 1)[None]  # HWC -> 1CHW
        logits = self.session.run(None, {self.session.get_inputs()[0].name: x})[0]
        mask = logits[0].argmax(0).astype(np.uint8)
        return np.array(Image.fromarray(mask).resize(img.size, Image.NEAREST))


class RoadExtractor(Segmenter):
    def __init__(self, path, road_classes=(6,), **kwargs):
        super().__init__(path, **kwargs)
        self.road_classes = road_classes

    def predict(self, img):
        return np.isin(super().predict(img), self.road_classes)


class DamageDetector(Segmenter):
    def __init__(self, path, classes, **kwargs):
        super().__init__(path, **kwargs)
        self.classes = classes  # {class_id: (name, (r, g, b))}


@dataclass
class Result:
    image: Image.Image
    damage: np.ndarray
    road: np.ndarray | None
    classes: dict

    @cached_property
    def stats(self):
        """% of road area per class"""
        area = max(
            int(self.road.sum()) if self.road is not None else self.damage.size, 1
        )
        return {
            name: 100 * int((self.damage == c).sum()) / area
            for c, (name, _) in self.classes.items()
        }

    @property
    def has_damage(self):
        return any(v > 0.1 for v in self.stats.values())

    def mask_image(self):
        """Grayscale mask: background 0, classes spread up to 255 (2 classes -> 0:background, 128:crack, 255:pothole)"""
        levels = np.linspace(0, 255, max(self.classes) + 1).round().astype(np.uint8)
        return Image.fromarray(levels[self.damage])

    def render(self, alpha=0.5, max_size=None, show_road=False):
        def _fit(mask, size):
            return np.array(Image.fromarray(mask).resize(size, Image.NEAREST))

        img, damage, road = self.image, self.damage, self.road
        if max_size:  # draw at display size: much faster while dragging the slider
            img = img.copy()
            img.thumbnail(max_size)
            damage = _fit(damage, img.size)
            if road is not None:
                road = _fit(road.astype(np.uint8), img.size).astype(bool)

        colors = {c: color for c, (_, color) in self.classes.items()}
        out = overlay(img, damage, colors, alpha)
        if show_road and road is not None:
            arr = np.asarray(out).copy()
            arr[~road] //= 3  # dim non-road to a third, so the road region stands out
            out = Image.fromarray(arr)
        return out


class RoadDamagePipeline:
    def __init__(self, detector, road=None):
        self.detector, self.road = detector, road

    def __call__(self, img):
        road = self.road.predict(img) if self.road else None
        damage = self.detector.predict(img)
        if road is not None:
            damage[~road] = 0
        return Result(img, damage, road, self.detector.classes)


def default_pipeline():
    detector = DamageDetector(
        resource_path("weights", "segformer-b0-finetune.onnx"),
        classes={1: ("Crack", (255, 0, 0)), 2: ("Pothole", (0, 0, 255))},
    )
    road_extractor = RoadExtractor(
        resource_path("weights", "segformer-b0-ade20k.onnx"),
        road_classes=(6,),
        size=(512, 512),
    )
    return RoadDamagePipeline(detector, road_extractor)
