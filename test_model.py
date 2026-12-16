import numpy as np
from PIL import Image

from model import RoadDamagePipeline


class Fake:
    def __init__(self, out, classes=None):
        self.out, self.classes = out, classes

    def predict(self, img):
        return self.out.copy()


img = Image.new("RGB", (4, 2))
road = np.array([[1, 1, 0, 0], [1, 1, 0, 0]], dtype=bool)
damage = np.array([[1, 0, 1, 2], [2, 0, 1, 0]], dtype=np.uint8)
classes = {1: ("Crack", (255, 0, 0)), 2: ("Pothole", (0, 0, 255))}

r = RoadDamagePipeline(Fake(damage, classes), Fake(road))(img)
assert (r.damage[~road] == 0).all()  # damage outside the road is removed
assert r.stats == {"Crack": 25.0, "Pothole": 25.0}  # 1 of 4 road pixels each
assert (
    RoadDamagePipeline(Fake(damage, classes))(img).stats["Crack"] == 37.5
)  # no road model
assert (
    np.array(r.mask_image()) == np.array([0, 128, 255])[r.damage]
).all()  # ids -> gray levels
print("ok")
