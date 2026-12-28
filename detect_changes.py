import argparse
from pathlib import Path

from PIL import Image, ImageOps


def load_image(path: str | Path) -> Image.Image:
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def main() -> None:
    parser = argparse.ArgumentParser(description="Load before and after photos.")
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()

    before = load_image(args.before)
    after = load_image(args.after)

    print(f"Before photo: {before.width} x {before.height}, {before.mode}")
    print(f"After photo: {after.width} x {after.height}, {after.mode}")


if __name__ == "__main__":
    main()
