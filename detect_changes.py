import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageOps
from transformers import AutoImageProcessor, AutoModelForObjectDetection

MODEL_NAME = "facebook/detr-resnet-50"


@dataclass
class Detection:
    label: str
    score: float
    box: list[float]  # [x1, y1, x2, y2] in pixels
    colors: list[float] | None = field(default=None, repr=False, compare=False)

    def to_dict(self) -> dict:
        return {"label": self.label, "score": self.score, "box": self.box}

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.box
        return ((x1 + x2) / 2, (y1 + y2) / 2)


def color_histogram(image: Image.Image, box: list[float]) -> list[float]:
    """Describe the colors inside a box as the share of pixels in each color group."""
    x1, y1, x2, y2 = box
    # Ignore the edges of the box, which often contain background.
    margin_x, margin_y = (x2 - x1) * 0.15, (y2 - y1) * 0.15
    crop = image.crop((x1 + margin_x, y1 + margin_y, x2 - margin_x, y2 - margin_y))
    pixels = crop.resize((32, 32)).tobytes()

    histogram = [0] * 64
    for offset in range(0, len(pixels), 3):
        red, green, blue = pixels[offset:offset + 3]
        group = (red // 64) * 16 + (green // 64) * 4 + (blue // 64)
        histogram[group] += 1
    return [count / (32 * 32) for count in histogram]


def color_difference(first: Detection, second: Detection) -> float:
    """Return 0 for identical colors and 1 for completely different colors."""
    if first.colors is None or second.colors is None:
        return 0.0
    return sum(abs(a - b) for a, b in zip(first.colors, second.colors)) / 2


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
                    colors=color_histogram(image, clipped),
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
                colors=detection.colors,
            )
        )
    return aligned


def match_best_pairs(
    before: list[Detection],
    after: list[Detection],
    used_before: set[int],
    used_after: set[int],
    diagonal: float,
    max_distance: float = math.inf,
) -> list[tuple[int, int]]:
    """Pair same-label objects, starting with the best match overall."""
    pairs = []
    for i, before_detection in enumerate(before):
        if i in used_before:
            continue
        for j, after_detection in enumerate(after):
            if j in used_after or after_detection.label != before_detection.label:
                continue
            distance = math.dist(before_detection.center, after_detection.center)
            if distance <= max_distance:
                cost = distance / diagonal + 0.8 * color_difference(before_detection, after_detection)
                pairs.append((cost, i, j))

    pairs.sort()
    matches = []
    for _, i, j in pairs:
        if i in used_before or j in used_after:
            continue
        used_before.add(i)
        used_after.add(j)
        matches.append((i, j))
    return matches


def compare_detections(
    before: list[Detection],
    after: list[Detection],
    image_size: tuple[int, int],
    movement_threshold: float = 0.05,
) -> dict:
    """Report which objects moved, stayed in place, appeared, or disappeared."""
    if not math.isfinite(movement_threshold) or movement_threshold < 0:
        raise ValueError("Movement threshold must be a finite, non-negative number.")

    diagonal = math.hypot(*image_size)
    used_before: set[int] = set()
    used_after: set[int] = set()
    changes = []
    unchanged = []

    def matched_item(i: int, j: int, status: str) -> dict:
        distance = math.dist(before[i].center, after[j].center)
        return {
            "status": status,
            "label": before[i].label,
            "before": before[i].to_dict(),
            "after": after[j].to_dict(),
            "distance_pixels": round(distance, 2),
        }

    # First, pair objects that stayed in place.
    stationary = match_best_pairs(
        before, after, used_before, used_after, diagonal, movement_threshold * diagonal
    )
    for i, j in stationary:
        unchanged.append(matched_item(i, j, "unchanged"))

    # Then, pair the remaining objects of the same label. These have moved.
    for i, j in match_best_pairs(before, after, used_before, used_after, diagonal):
        changes.append(matched_item(i, j, "moved"))

    for j, detection in enumerate(after):
        if j not in used_after:
            changes.append(
                {
                    "status": "appeared",
                    "label": detection.label,
                    "before": None,
                    "after": detection.to_dict(),
                    "distance_pixels": None,
                }
            )

    for i, detection in enumerate(before):
        if i not in used_before:
            changes.append(
                {
                    "status": "disappeared",
                    "label": detection.label,
                    "before": detection.to_dict(),
                    "after": None,
                    "distance_pixels": None,
                }
            )

    changes = [{"id": number, **change} for number, change in enumerate(changes, start=1)]
    summary = {
        status: sum(change["status"] == status for change in changes)
        for status in ("moved", "appeared", "disappeared")
    }
    summary["unchanged"] = len(unchanged)

    return {
        "image_size": {"width": image_size[0], "height": image_size[1]},
        "movement_threshold": movement_threshold,
        "summary": summary,
        "changes": changes,
        "unchanged": unchanged,
    }


COLORS = {
    "original": (255, 140, 0),
    "new": (0, 120, 255),
    "appeared": (0, 170, 70),
    "disappeared": (230, 30, 60),
}


def box_center(box: list[float]) -> tuple[float, float]:
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def render_changes(after: Image.Image, result: dict) -> Image.Image:
    """Draw the changes on a copy of the after photo."""
    image = after.copy()
    draw = ImageDraw.Draw(image)
    width = max(2, max(image.size) // 300)

    for change in result["changes"]:
        status = change["status"]
        if status == "moved":
            original_box = change["before"]["box"]
            new_box = change["after"]["box"]
            draw.rectangle(original_box, outline=COLORS["original"], width=width)
            draw.rectangle(new_box, outline=COLORS["new"], width=width)
            draw.line(
                (box_center(original_box), box_center(new_box)),
                fill=COLORS["new"],
                width=width,
            )
        elif status == "appeared":
            draw.rectangle(change["after"]["box"], outline=COLORS["appeared"], width=width)
        elif status == "disappeared":
            draw.rectangle(change["before"]["box"], outline=COLORS["disappeared"], width=width)

    return image


def main() -> None:
    parser = argparse.ArgumentParser(description="Find moved objects in before and after photos.")
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--confidence", type=float, default=0.7)
    parser.add_argument("--device", default="cpu", help="cpu, cuda, or mps")
    parser.add_argument(
        "--movement-threshold",
        type=float,
        default=0.05,
        help="Movement threshold as a fraction of the image diagonal.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    before = load_image(args.before)
    after = load_image(args.after)
    detector = Detector(device=args.device)
    before_detections = detector.detect(before, args.confidence)
    after_detections = detector.detect(after, args.confidence)
    before_detections = align_to_after(before_detections, before.size, after.size)

    result = compare_detections(
        before_detections, after_detections, after.size, args.movement_threshold
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    render_changes(after, result).save(args.output_dir / "annotated.png")
    report = json.dumps(result, indent=2)
    (args.output_dir / "changes.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
