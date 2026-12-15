import os
import sys
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import onnxruntime as ort
from PIL import Image

SIZE = 512
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
COLORS = {1: (255, 0, 0), 2: (0, 0, 255)}  # 1 = crack (red), 2 = pothole (blue)


def resource_path(name):
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, name)


_session = None


def _get_session():
    global _session
    if _session is None:                      # load on first use, so the window opens fast
        _session = ort.InferenceSession(resource_path(os.path.join("weights", "segformer.onnx")))
    return _session


def predict(img):
    session = _get_session()
    x = np.asarray(img.resize((SIZE, SIZE)), dtype=np.float32) / 255.0
    x = (x - MEAN) / STD
    x = x.transpose(2, 0, 1)[None]            # HWC -> 1CHW
    logits = session.run(None, {session.get_inputs()[0].name: x})[0]
    mask = logits[0].argmax(0).astype(np.uint8)
    return np.array(Image.fromarray(mask).resize(img.size, Image.NEAREST))


def overlay(img, mask, alpha=0.5):
    out = np.asarray(img).astype(np.float32)
    for cls, color in COLORS.items():
        m = mask == cls
        out[m] = (1 - alpha) * out[m] + alpha * np.array(color)
    return Image.fromarray(out.astype(np.uint8))