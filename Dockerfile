FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/opt/huggingface

WORKDIR /app

# Install CPU builds of PyTorch, which are much smaller than the GPU builds.
RUN pip install --no-cache-dir torch==2.16.0 torchvision==0.29.1 \
    --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download the model while building so workers start without internet access.
RUN python -c "from transformers import AutoImageProcessor, AutoModelForObjectDetection; \
    AutoImageProcessor.from_pretrained('facebook/detr-resnet-50'); \
    AutoModelForObjectDetection.from_pretrained('facebook/detr-resnet-50')" \
    && chmod -R a+rX /opt/huggingface

COPY detect_changes.py .
COPY service ./service

RUN useradd --create-home --uid 10001 app \
    && mkdir /data \
    && chown app:app /data
USER app

ENV HF_HUB_OFFLINE=1 \
    STORAGE_DIR=/data

EXPOSE 8000
CMD ["uvicorn", "service.api:app", "--host", "0.0.0.0", "--port", "8000"]
