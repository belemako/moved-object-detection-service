import argparse
from pathlib import Path

import torch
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

    def detect(self, image: Image.Image, threshold: float = 0.7) -> list[dict]:
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            outputs = self.model(**inputs)

        target_sizes = torch.tensor([[image.height, image.width]], device=self.device)
        result = self.processor.post_process_object_detection(
            outputs, threshold=threshold, target_sizes=target_sizes
        )[0]

        detections = []
        for score, label, box in zip(result["scores"], result["labels"], result["boxes"]):
            detections.append(
                {
                    "label": self.model.config.id2label[int(label)],
                    "score": round(float(score), 4),
                    "box": [round(value, 2) for value in box.tolist()],
                }
            )
        return detections


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect objects in before and after photos.")
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()

    before = load_image(args.before)
    after = load_image(args.after)

    print(f"Before photo: {before.width} x {before.height}, {before.mode}")
    print(f"After photo: {after.width} x {after.height}, {after.mode}")

    detector = Detector()
    for name, image in (("Before", before), ("After", after)):
        print(f"{name} photo:")
        for detection in detector.detect(image):
            print(
                f"  {detection['label']}: "
                f"confidence={detection['score']}, box={detection['box']}"
            )


if __name__ == "__main__":
    main()
