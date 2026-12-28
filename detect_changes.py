import argparse
from pathlib import Path

from PIL import Image, ImageOps
from transformers import AutoImageProcessor, AutoModelForObjectDetection

MODEL_NAME = "facebook/detr-resnet-50"


def load_image(path: str | Path) -> Image.Image:
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


class Detector:
    def __init__(self, model_name: str = MODEL_NAME, device: str | None = None):
        self.device = device or "cpu"
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModelForObjectDetection.from_pretrained(model_name)
        self.model.to(self.device).eval()


def main() -> None:
    parser = argparse.ArgumentParser(description="Load before and after photos.")
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()

    before = load_image(args.before)
    after = load_image(args.after)

    print(f"Before photo: {before.width} x {before.height}, {before.mode}")
    print(f"After photo: {after.width} x {after.height}, {after.mode}")

    detector = Detector()
    print(f"Loaded model: {MODEL_NAME} on {detector.device}")
    labels = [label for label in detector.model.config.id2label.values() if label != "N/A"]
    print(f"The model recognizes {len(labels)} object categories.")
    print("First 10 categories:", ", ".join(labels[:10]))


if __name__ == "__main__":
    main()
