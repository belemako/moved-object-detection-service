import argparse
import json
import math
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


def align_to_after(
    before: list[Detection],
    before_size: tuple[int, int],
    after_size: tuple[int, int],
) -> list[Detection]:
    """Express the before photo's boxes in the after photo's pixel coordinates."""
    before_width, before_height = before_size
    after_width, after_height = after_size
    before_ratio = before_width / before_height
    after_ratio = after_width / after_height

    if abs(before_ratio / after_ratio - 1) > 0.02:
        raise ValueError(
            "The photos must have the same aspect ratio because they should come from a fixed camera."
        )

    scale_x = after_width / before_width
    scale_y = after_height / before_height
    aligned = []
    for detection in before:
        x1, y1, x2, y2 = detection.box
        aligned.append(
            Detection(
                label=detection.label,
                score=detection.score,
                box=[
                    round(x1 * scale_x, 2),
                    round(y1 * scale_y, 2),
                    round(x2 * scale_x, 2),
                    round(y2 * scale_y, 2),
                ],
            )
        )
    return aligned


def find_closest_match(
    detection: Detection,
    candidates: list[Detection],
    used: set[int],
    max_distance: float | None = None,
) -> int | None:
    """Find the closest unused candidate with the same label."""
    best_index = None
    best_distance = math.inf

    for index, candidate in enumerate(candidates):
        if index in used or candidate.label != detection.label:
            continue
        distance = math.dist(detection.center, candidate.center)
        if max_distance is not None and distance > max_distance:
            continue
        if distance < best_distance:
            best_distance = distance
            best_index = index

    return best_index


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect objects in before and after photos.")
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--confidence", type=float, default=0.7)
    parser.add_argument("--device", default="cpu", help="cpu, cuda, or mps")
    parser.add_argument(
        "--movement-threshold",
        type=float,
        default=0.05,
        help="Minimum movement as a fraction of the image diagonal.",
    )
    args = parser.parse_args()

    before = load_image(args.before)
    after = load_image(args.after)
    detector = Detector(device=args.device)
    before_detections = detector.detect(before, args.confidence)
    after_detections = detector.detect(after, args.confidence)
    before_detections = align_to_after(before_detections, before.size, after.size)

    diagonal = math.hypot(after.width, after.height)
    max_distance = args.movement_threshold * diagonal
    used_after: set[int] = set()
    used_before: set[int] = set()
    matches = []

    def add_match(before_index: int, after_index: int, status: str) -> None:
        before_detection = before_detections[before_index]
        after_detection = after_detections[after_index]
        distance = math.dist(before_detection.center, after_detection.center)
        used_before.add(before_index)
        used_after.add(after_index)
        matches.append(
            {
                "status": status,
                "label": before_detection.label,
                "before": asdict(before_detection),
                "after": asdict(after_detection),
                "distance_pixels": round(distance, 2),
            }
        )

    # First, pair objects that stayed in place.
    for before_index, before_detection in enumerate(before_detections):
        match_index = find_closest_match(before_detection, after_detections, used_after)
        if match_index is None:
            continue
        distance = math.dist(before_detection.center, after_detections[match_index].center)
        if distance <= max_distance:
            add_match(before_index, match_index, "unchanged")

    # Then, pair the remaining objects of the same label. These have moved.
    for before_index, before_detection in enumerate(before_detections):
        if before_index in used_before:
            continue
        match_index = find_closest_match(before_detection, after_detections, used_after)
        if match_index is None:
            matches.append(
                {
                    "status": "disappeared",
                    "label": before_detection.label,
                    "before": asdict(before_detection),
                    "after": None,
                    "distance_pixels": None,
                }
            )
            continue
        add_match(before_index, match_index, "moved")

    for index, after_detection in enumerate(after_detections):
        if index not in used_after:
            matches.append(
                {
                    "status": "appeared",
                    "label": after_detection.label,
                    "before": None,
                    "after": asdict(after_detection),
                    "distance_pixels": None,
                }
            )

    print(json.dumps(matches, indent=2))


if __name__ == "__main__":
    main()
