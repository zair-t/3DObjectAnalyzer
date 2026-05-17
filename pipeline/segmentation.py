from __future__ import annotations

import torch

import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Literal

SegMethod = Literal["yolo", "grounded_sam"]

_HERE = Path(__file__).parent
_WEIGHTS = _HERE.parent.parent / "weights"

YOLO_MODEL_PATH  = str(_HERE.parent.parent / "nir" / "yolov8m-seg.pt")
GDINO_CONFIG     = str(_WEIGHTS / "GroundingDINO_SwinT_OGC.py")
GDINO_CHECKPOINT = str(_WEIGHTS / "groundingdino_swint_ogc.pth")
SAM_CHECKPOINT   = str(_WEIGHTS / "sam_vit_b_01ec64.pth")
SAM_MODEL_TYPE   = "vit_b"

COCO_CLASSES = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
    'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
    'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
    'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
    'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
    'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
    'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair',
    'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
    'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator',
    'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush',
]

# Lazy singletons
_yolo_model = None
_gdino = None
_sam_predictor = None


def _require_cuda() -> None:
    if not torch.cuda.is_available():
        cuda_build = getattr(torch.version, "cuda", None)
        raise RuntimeError(
            "CUDA is not available to PyTorch; refusing to run segmentation on CPU. "
            f"PyTorch CUDA build: {cuda_build}. Check `nvidia-smi` and NVIDIA driver."
        )


def free_segmentation_models(method: SegMethod):
    import gc

    global _yolo_model, _gdino, _sam_predictor

    if method == "yolo":
        _yolo_model = None
    elif method == "grounded_sam":
        if _sam_predictor is not None:
            try:
                _sam_predictor.reset_image()
            except Exception:
                pass
        _gdino = None
        _sam_predictor = None
    else:
        _yolo_model = None
        _gdino = None
        _sam_predictor = None

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


# ── Public API ──────────────────────────────────────────────────────────────

def segment_image(
    image_path: str,
    text_prompt: str,
    method: SegMethod = "grounded_sam",
    conf_threshold: float = 0.35,
    selection: Literal["center", "confidence", "smallest"] = "center",
) -> tuple[Optional[np.ndarray], np.ndarray, str]:
    if method == "yolo":
        return _segment_yolo(image_path, text_prompt, conf_threshold)
    elif method == "grounded_sam":
        return _segment_grounded_sam(
            image_path, text_prompt,
            box_threshold=conf_threshold,
            selection=selection
        )
    else:
        raise ValueError(f"Unknown segmentation method: {method!r}")


# ── YOLOv8m-seg (COCO classes only) ─────────────────────────────────────────

def _get_yolo():
    global _yolo_model
    _require_cuda()
    if _yolo_model is None:
        from ultralytics import YOLO
        _yolo_model = YOLO(YOLO_MODEL_PATH)
    return _yolo_model


def _find_class_ids(object_name: str) -> list[int]:
    """Fuzzy substring match of user text against COCO class names."""
    query = object_name.lower().strip()
    matched = [i for i, n in enumerate(COCO_CLASSES) if query in n or n in query]
    return matched if matched else list(range(len(COCO_CLASSES)))


def _segment_yolo(image_path: str, object_name: str, conf_threshold: float
                  ) -> tuple[Optional[np.ndarray], np.ndarray, str]:
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise ValueError(f"Cannot read image: {image_path}")
    h, w = img_bgr.shape[:2]

    model = _get_yolo()
    class_ids = _find_class_ids(object_name)
    results = model(img_bgr, conf=conf_threshold, classes=class_ids, verbose=False)

    mask, label, best_conf = None, "not found", 0.0
    if results and results[0].masks is not None:
        boxes = results[0].boxes
        masks_data = results[0].masks.data.cpu().numpy()
        for i in range(len(boxes)):
            conf = float(boxes.conf[i].cpu())
            cls = int(boxes.cls[i].cpu())
            if conf > best_conf:
                best_conf = conf
                raw = masks_data[i]
                mask = cv2.resize(raw, (w, h), interpolation=cv2.INTER_NEAREST)
                mask = (mask > 0.5).astype(np.uint8)
                label = f"{COCO_CLASSES[cls]} ({conf:.2f})"

    vis = _annotate(img_bgr, mask, label, object_name)
    return mask, vis, label


# ── Grounded-SAM (open-vocabulary) ───────────────────────────────────────────

def _get_gdino():
    global _gdino
    _require_cuda()
    if _gdino is None:
        import torch
        from groundingdino.util.inference import load_model
        device = "cuda"
        _gdino = load_model(GDINO_CONFIG, GDINO_CHECKPOINT, device=device)
    return _gdino


def _get_sam_predictor():
    global _sam_predictor
    _require_cuda()
    if _sam_predictor is None:
        import torch
        from segment_anything import sam_model_registry, SamPredictor
        device = "cuda"
        sam = sam_model_registry[SAM_MODEL_TYPE](checkpoint=SAM_CHECKPOINT)
        sam.to(device)
        _sam_predictor = SamPredictor(sam)
    return _sam_predictor


def _segment_grounded_sam(image_path: str, text_prompt: str,
                          box_threshold: float = 0.30,
                          text_threshold: float = 0.25,
                          selection: str = "center"
                          ) -> tuple[Optional[np.ndarray], np.ndarray, str]:
    import torch
    from groundingdino.util.inference import predict, load_image

    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise ValueError(f"Cannot read image: {image_path}")
    h, w = img_bgr.shape[:2]
    _require_cuda()
    device = "cuda"

    image_source, image_tensor = load_image(image_path)
    boxes, logits, phrases = predict(
        model=_get_gdino(),
        image=image_tensor,
        caption=text_prompt,
        box_threshold=box_threshold,
        text_threshold=text_threshold,
        device=device,
    )

    if len(boxes) == 0:
        return None, _annotate(img_bgr, None, "not found", text_prompt), "not found"

    boxes_xyxy = _cxcywh_to_xyxy(boxes, w, h)
    
    if selection == "center":
        best_idx = _select_central_box(boxes_xyxy, w, h)
    elif selection == "confidence":
        best_idx = int(torch.argmax(logits).item())   # highest confidence
    elif selection == "smallest":
        areas = (boxes_xyxy[:, 2] - boxes_xyxy[:, 0]) * (boxes_xyxy[:, 3] - boxes_xyxy[:, 1])
        best_idx = int(np.argmin(areas))
    else:
        raise ValueError(f"Unknown selection: {selection}")

    best_box = boxes_xyxy[best_idx]
    best_conf = float(logits[best_idx])

    sam = _get_sam_predictor()
    sam.set_image(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    masks, _, _ = sam.predict(box=best_box, multimask_output=False)
    mask = masks[0].astype(np.uint8)

    label = f"{phrases[best_idx]} ({best_conf:.2f})"
    vis = _annotate(img_bgr, mask, label, text_prompt)
    return mask, vis, label


# ── Shared helpers ───────────────────────────────────────────────────────────

def _cxcywh_to_xyxy(boxes, w: int, h: int) -> np.ndarray:
    out = boxes.cpu().numpy().copy()
    out[:, 0] *= w; out[:, 1] *= h
    out[:, 2] *= w; out[:, 3] *= h
    cx, cy, bw, bh = out[:, 0], out[:, 1], out[:, 2], out[:, 3]
    return np.stack([cx - bw/2, cy - bh/2, cx + bw/2, cy + bh/2], axis=1)


def _select_central_box(boxes: np.ndarray, w: int, h: int) -> int:
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    cy = (boxes[:, 1] + boxes[:, 3]) / 2
    return int(np.argmin(np.hypot(cx - w/2, cy - h/2)))


def _annotate(img_bgr: np.ndarray, mask: Optional[np.ndarray],
              label: str, prompt: str) -> np.ndarray:
    vis = img_bgr.copy()
    if mask is not None:
        overlay = vis.copy()
        overlay[mask == 1] = (0, 200, 80)
        cv2.addWeighted(overlay, 0.4, vis, 0.6, 0, vis)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, (0, 255, 0), 2)
        cv2.putText(vis, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    else:
        cv2.putText(vis, f"'{prompt}' not detected", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 60, 255), 2)
    return vis
