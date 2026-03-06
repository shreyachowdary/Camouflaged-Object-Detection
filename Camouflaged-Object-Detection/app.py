#!/usr/bin/env python
"""
Camouflaged Object Detection - Web App
FastAPI backend with HTML/CSS/JS frontend. No Streamlit.
Run: python app.py
"""

import base64
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from models import CODUNet


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def load_model(checkpoint_path: str, config_path: str = None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(checkpoint_path, map_location=device)

    if config_path and Path(config_path).exists():
        cfg = load_config(config_path)
        model = CODUNet(
            backbone=cfg["model"].get("backbone", "resnet50"),
            pretrained=False,
            num_classes=cfg["model"].get("num_classes", 1),
        )
    else:
        model = CODUNet(backbone="resnet50", pretrained=False, num_classes=1)

    state = ckpt.get("model", ckpt)
    model.load_state_dict(state, strict=False)
    model = model.to(device)
    model.eval()
    return model, device


def preprocess(image: np.ndarray, size: tuple = (256, 256)) -> torch.Tensor:
    img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (size[1], size[0]))
    img = img.astype(np.float32) / 255.0
    img = (img - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
    img = img.transpose(2, 0, 1)[np.newaxis, ...]
    return torch.from_numpy(img).float()


def postprocess(pred: torch.Tensor, orig_shape: tuple) -> np.ndarray:
    pred = pred.squeeze().cpu().numpy()
    pred = (pred * 255).astype(np.uint8)
    pred = cv2.resize(pred, (orig_shape[1], orig_shape[0]), interpolation=cv2.INTER_LINEAR)
    return pred


def create_detection_view(image: np.ndarray, pred: np.ndarray, conf_thresh: float = 0.5) -> np.ndarray:
    """YOLO-style: tight bbox from model prediction coordinates only. Never use image border."""
    img = image.copy()
    h, w = pred.shape[:2]
    total_pixels = h * w
    max_box_ratio = 0.35  # Never draw box > 35% of image

    flat = pred.ravel()
    x1 = y1 = x2 = y2 = None

    # Bounding box = spatial extent of top prediction pixels (model output only)
    for pct in [0.05, 0.02, 0.01, 0.005, 0.002]:
        n = max(30, int(pct * total_pixels))
        if n >= len(flat):
            continue
        thresh_val = np.partition(flat, -n)[-n]
        mask = pred >= thresh_val
        if np.sum(mask) < 20:
            continue
        ys, xs = np.where(mask)
        bx1, bx2 = int(np.min(xs)), int(np.max(xs)) + 1
        by1, by2 = int(np.min(ys)), int(np.max(ys)) + 1
        box_area = (bx2 - bx1) * (by2 - by1)
        if box_area <= max_box_ratio * total_pixels and (bx2 - bx1) >= 8 and (by2 - by1) >= 8:
            x1, y1, x2, y2 = bx1, by1, bx2, by2
            break

    if x1 is None:
        return img  # No valid tight box - show image without annotation

    # Red bounding box (model coordinates)
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
    # Filled red label at top-left of bbox
    (tw, th), _ = cv2.getTextSize("Object", cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    label_y1 = max(y1 - th - 6, 0)
    cv2.rectangle(img, (x1, label_y1), (x1 + tw + 8, y1), (0, 0, 255), -1)
    cv2.putText(img, "Object", (x1 + 4, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return img


def encode_image(arr: np.ndarray) -> str:
    _, buf = cv2.imencode(".png", arr)
    return base64.b64encode(buf).decode("utf-8")


# --- App setup ---
app = FastAPI(title="Camouflaged Object Detection")

MODEL_PATH = ROOT / "checkpoints" / "sample_exp" / "best.pth"
CONFIG_PATH = ROOT / "configs" / "sample_quick.yaml"
INPUT_SIZE = (256, 256)

_model = None
_device = None


def get_model():
    global _model, _device
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model not found at {MODEL_PATH}. Run training first: python train.py -c configs/sample_quick.yaml -d datasets/sample"
            )
        _model, _device = load_model(str(MODEL_PATH), str(CONFIG_PATH))
    return _model, _device


class DetectRequest(BaseModel):
    image: str  # base64-encoded image data


class DetectBatchRequest(BaseModel):
    images: list[str]  # base64-encoded images


def _decode_image(img_data: str):
    if "," in img_data:
        img_data = img_data.split(",")[1]
    img_bytes = base64.b64decode(img_data)
    nparr = np.frombuffer(img_bytes, np.uint8)
    return cv2.imdecode(nparr, cv2.IMREAD_COLOR)


@app.post("/api/detect")
async def detect(req: DetectRequest):
    """Run camouflaged object detection on uploaded image (base64)."""
    try:
        image = _decode_image(req.image)
        if image is None:
            raise HTTPException(400, "Could not decode image")
    except Exception as e:
        raise HTTPException(400, str(e))

    try:
        model, device = get_model()
    except FileNotFoundError as e:
        raise HTTPException(503, str(e))
    orig_shape = image.shape[:2]
    x = preprocess(image, INPUT_SIZE).to(device)

    with torch.no_grad():
        pred = model(x)

    mask = postprocess(pred, orig_shape)
    detection = create_detection_view(image, mask)

    return JSONResponse({
        "detection": f"data:image/png;base64,{encode_image(detection)}",
    })


@app.post("/api/detect-batch")
async def detect_batch(req: DetectBatchRequest):
    """Run detection on multiple images. Returns list of annotated images (red box + 'Object' label)."""
    try:
        model, device = get_model()
    except FileNotFoundError as e:
        raise HTTPException(503, str(e))
    results = []
    for img_data in req.images:
        try:
            image = _decode_image(img_data)
            if image is None:
                results.append(None)
                continue
        except Exception:
            results.append(None)
            continue
        orig_shape = image.shape[:2]
        x = preprocess(image, INPUT_SIZE).to(device)
        with torch.no_grad():
            pred = model(x)
        mask = postprocess(pred, orig_shape)
        detection = create_detection_view(image, mask)
        results.append(f"data:image/png;base64,{encode_image(detection)}")
    return JSONResponse({"detections": results})


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/", response_class=HTMLResponse)
async def index():
    html_path = ROOT / "static" / "index.html"
    if html_path.exists():
        return HTMLResponse(html_path.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>Camouflaged Object Detection</h1><p>static/index.html not found</p>")

static_dir = ROOT / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
