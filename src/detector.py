"""YOLOv8 ONNX inference with manual decode + NMS (no torch dependency).

Why ONNX Runtime instead of ultralytics for the app:
  * Light deployment: avoids shipping torch+ultralytics to Streamlit Cloud.
  * GPU locally: uses DmlExecutionProvider (DirectML) on the AMD iGPU when
    available; falls back to CPU on the cloud automatically.

The model is a standard YOLOv8 detect export:
  input  'images' : float32 [1, 3, 640, 640], RGB, 0-1, letterboxed.
  output          : float32 [1, 4+nc, 8400] -> (cx, cy, w, h, *class_scores).
Class scores are already sigmoid-activated; there is no separate objectness.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

from .calorie_estimator import Detection
from .config import CONF_THRESHOLD, IOU_THRESHOLD, IMG_SIZE, NUM_CLASSES


def _select_providers() -> list[str]:
    """Prefer DirectML (AMD GPU) locally, else CPU (e.g. Streamlit Cloud)."""
    available = ort.get_available_providers()
    providers: list[str] = []
    if "DmlExecutionProvider" in available:
        providers.append("DmlExecutionProvider")
    providers.append("CPUExecutionProvider")
    return providers


class FoodDetector:
    """Loads a YOLOv8 ONNX model and runs detection returning Detection objects."""

    def __init__(
        self,
        model_path: str | Path,
        conf: float = CONF_THRESHOLD,
        iou: float = IOU_THRESHOLD,
        imgsz: int = IMG_SIZE,
    ) -> None:
        self.model_path = str(model_path)
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.session = ort.InferenceSession(self.model_path, providers=_select_providers())
        self.input_name = self.session.get_inputs()[0].name
        self.provider = self.session.get_providers()[0]

    # --------------------------- preprocessing --------------------------- #
    def _letterbox(self, img: np.ndarray) -> tuple[np.ndarray, float, int, int]:
        """Resize keeping aspect ratio, pad to a square imgsz. Returns padded
        image and the (ratio, pad_x, pad_y) needed to map boxes back."""
        h, w = img.shape[:2]
        ratio = min(self.imgsz / h, self.imgsz / w)
        nh, nw = round(h * ratio), round(w * ratio)
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.imgsz, self.imgsz, 3), 114, dtype=np.uint8)
        pad_x, pad_y = (self.imgsz - nw) // 2, (self.imgsz - nh) // 2
        canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized
        return canvas, ratio, pad_x, pad_y

    def _preprocess(self, img_rgb: np.ndarray):
        canvas, ratio, pad_x, pad_y = self._letterbox(img_rgb)
        blob = canvas.astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[None]  # HWC -> 1,C,H,W
        return np.ascontiguousarray(blob), ratio, pad_x, pad_y

    # --------------------------- inference ------------------------------- #
    def detect(self, image: Image.Image) -> list[Detection]:
        img_rgb = np.array(image.convert("RGB"))
        orig_h, orig_w = img_rgb.shape[:2]
        blob, ratio, pad_x, pad_y = self._preprocess(img_rgb)

        outputs = self.session.run(None, {self.input_name: blob})[0]  # [1, 4+nc, N]
        preds = np.squeeze(outputs, 0).T                              # [N, 4+nc]

        boxes_xywh = preds[:, :4]
        scores_all = preds[:, 4:4 + NUM_CLASSES]
        class_ids = scores_all.argmax(axis=1)
        confidences = scores_all.max(axis=1)

        keep = confidences > self.conf
        boxes_xywh, class_ids, confidences = boxes_xywh[keep], class_ids[keep], confidences[keep]
        if len(boxes_xywh) == 0:
            return []

        # xywh (center) -> xyxy in letterboxed space, then undo letterbox.
        cx, cy, bw, bh = boxes_xywh.T
        x1 = (cx - bw / 2 - pad_x) / ratio
        y1 = (cy - bh / 2 - pad_y) / ratio
        x2 = (cx + bw / 2 - pad_x) / ratio
        y2 = (cy + bh / 2 - pad_y) / ratio
        x1 = np.clip(x1, 0, orig_w); x2 = np.clip(x2, 0, orig_w)
        y1 = np.clip(y1, 0, orig_h); y2 = np.clip(y2, 0, orig_h)

        # NMS (class-agnostic boxes in [x, y, w, h] format for cv2).
        nms_boxes = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1).tolist()
        idxs = cv2.dnn.NMSBoxes(nms_boxes, confidences.tolist(), self.conf, self.iou)
        if len(idxs) == 0:
            return []
        idxs = np.array(idxs).flatten()

        detections: list[Detection] = []
        for i in idxs:
            detections.append(
                Detection(
                    class_id=int(class_ids[i]),
                    confidence=float(confidences[i]),
                    x1=float(x1[i]), y1=float(y1[i]),
                    x2=float(x2[i]), y2=float(y2[i]),
                )
            )
        return detections
