# Moved object detection

Compare two photos taken by the same fixed camera to find objects that moved,
appeared, or disappeared. Detection uses `facebook/detr-resnet-50`.

## Setup

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

## Usage

```bash
.venv/bin/python detect_changes.py samples/cats_before.jpg samples/cats_after.jpg --output-dir outputs/cats
```

The command writes `annotated.png` and `changes.json` to the output directory.

- `--confidence`: Minimum detection confidence, default `0.7`.
- `--movement-threshold`: Movement threshold as a fraction of the image diagonal,
  default `0.05` (5%).
- `--device`: `cpu` (default), `cuda`, or `mps`.
- `--output-dir`: Folder for the results, default `outputs`.

Objects are matched only when they have the same label. The matcher first pairs
objects that stayed in place, then pairs the remaining objects using distance
and color.
