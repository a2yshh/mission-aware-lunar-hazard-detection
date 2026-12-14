"""Optional lunar-trained detector, pinned to an independently distributed artifact."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from .craters import Detections, make_box
from .scene import number

MODEL = "huseyincavus/lunar-trn-ft-real"
REVISION = "1048d96870f1bf40ddc6424b7a781e01e55619ca"
SHA256 = "9ac00b954522f64752cae30b5c1eee3a9a1fcd287f9324e8976068d08f3a6d6d"
MODEL_URL = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/best.pt"


def download_checkpoint(path):
    """Explicit acquisition only; analysis never downloads model files."""
    path = Path(path)
    if path.exists():
        _verify(path)
        return
    with urlopen(MODEL_URL, timeout=60) as response:
        data = response.read(21_000_000)
    if sha256(data).hexdigest() != SHA256:
        raise ValueError("Downloaded lunar checkpoint failed SHA-256 verification")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as file:
        file.write(data)


def _verify(path):
    if not path.is_file():
        raise ValueError(f"Lunar checkpoint missing at {path}. Run the download-model command")
    with path.open("rb") as file:
        digest = sha256(file.read(21_000_000)).hexdigest()
    if digest != SHA256:
        raise ValueError("Only the documented lunar checkpoint with the pinned SHA-256 is accepted")


@dataclass(frozen=True)
class LunarYoloDetector:
    weights: Path
    confidence: float = .25
    input_size: int = 1024
    device: str = "cpu"

    def __post_init__(self):
        object.__setattr__(self, "weights", Path(self.weights).resolve())
        object.__setattr__(self, "confidence", number(self.confidence, "model confidence",
                                                      minimum=0, maximum=1))
        if type(self.input_size) is not int or not 32 <= self.input_size <= 2048:
            raise ValueError("Model input_size must be an integer from 32 to 2048")

    def detect(self, image):
        image.validate(image.grid)
        _verify(self.weights)
        try:
            from ultralytics import YOLO, __version__ as ultralytics_version
        except ImportError as error:
            raise RuntimeError("Install requirements-learned.txt to use the lunar checkpoint") from error
        bgr = np.ascontiguousarray(image.rgb[:, :, ::-1])
        bgr[~image.valid] = 0
        model = YOLO(str(self.weights), task="detect")
        prediction = model.predict(bgr, imgsz=self.input_size, conf=self.confidence, iou=.7,
                                   device=self.device, max_det=300, verbose=False, save=False)[0]
        boxes = []
        for coords, confidence in zip(prediction.boxes.xyxy.cpu().tolist(),
                                      prediction.boxes.conf.cpu().tolist()):
            if coords[0] >= coords[2] or coords[1] >= coords[3]:
                continue
            boxes.append(make_box(coords, image.grid, bbox_format="xyxy", coordinates="pixels",
                                  confidence=confidence))
        return Detections(image.grid, tuple(boxes), "experimental_lunar_yolo",
                          {"kind": "computed_predictions", "model": MODEL, "url": MODEL_URL,
                           "weights_license": "MIT (model card)", "sha256": SHA256,
                           "image": image.provenance, "confidence_threshold": self.confidence,
                           "input_size": self.input_size, "device": self.device, "nms_iou": .7,
                           "max_detections": 300, "ultralytics_version": ultralytics_version,
                           "preprocessing": "RGB to BGR uint8, then Ultralytics letterbox and scaling",
                           "output_format": "xyxy_pixels_before_scaling"}, image.valid)
