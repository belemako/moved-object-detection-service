import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from PIL import Image, ImageOps
from transformers import AutoImageProcessor, AutoModelForObjectDetection

MODEL_NAME = "facebook/detr-resnet-50"


@dataclass
class Detection:
    label: str
    score: float
    box: list[float]  # [x1, y1, x2, y2] in pixels

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.box
        return ((x1 + x2) / 2, (y1 + y2) / 2)


def load_image(path: str | Path) -> Image.Image:
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


class Detector:
    def __init__(self, model_name: str = MODEL_NAME, device: str | None = None):
        self.device = device or "cpu"
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModelForObjectDetection.from_pretrained(model_name)
        self.model.to(self.device).eval()

    def detect(self, image: Image.Image, threshold: float = 0.7) -> list[Detection]:
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            outputs = self.model(**inputs)
        target_sizes = torch.tensor([[image.height, image.width]], device=self.device)
        result = self.processor.post_process_object_detection(
            outputs, threshold=threshold, target_sizes=target_sizes
        )[0]

        detections = []
        for score, label, box in zip(result["scores"], result["labels"], result["boxes"]):
            x1, y1, x2, y2 = box.tolist()
            clipped = [
                max(0.0, min(float(image.width), x1)),
                max(0.0, min(float(image.height), y1)),
                max(0.0, min(float(image.width), x2)),
                max(0.0, min(float(image.height), y2)),
            ]
            if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
                continue
            detections.append(
                Detection(
                    label=self.model.config.id2label[int(label)],
                    score=round(float(score), 4),
                    box=[round(value, 2) for value in clipped],
                )
            )
        return sorted(detections, key=lambda detection: detection.score, reverse=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect objects in before and after photos.")
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--confidence", type=float, default=0.7)
    parser.add_argument("--device", default="cpu", help="cpu, cuda, or mps")
    args = parser.parse_args()

    before = load_image(args.before)
    after = load_image(args.after)
    detector = Detector(device=args.device)
    result = {
        "before": [asdict(d) for d in detector.detect(before, args.confidence)],
        "after": [asdict(d) for d in detector.detect(after, args.confidence)],
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
