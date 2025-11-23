# src/auto_detector.py
import numpy as np
import cv2
from typing import List, Dict, Any, Tuple
from pathlib import Path

YOLO_WEIGHTS = Path("models/yolov8n.pt")

def get_yolo_detector():
    try:
        from ultralytics import YOLO
        # prefer user-provided weights in models/
        weights = str(YOLO_WEIGHTS) if YOLO_WEIGHTS.exists() else "yolov8n.pt"
        return YOLO(weights)
    except Exception as e:
        raise RuntimeError(f"YOLO detector unavailable: {e}")


def proposals_from_yolo(frame_bgr, conf_thresh=0.25):
    """
    Returns a list of proposals: each is dict {bbox: (x0,y0,x1,y1), score: float, label: str}
    Coordinates are pixel coordinates in frame (x,y).
    """
    dets = []
    detector = get_yolo_detector()
    # YOLO expects BGR or RGB; ultralytics accepts numpy images directly
    results = detector(frame_bgr, imgsz=640, conf=conf_thresh, verbose=False)
    # results is a list; take first
    if len(results) == 0:
        return dets
    r = results[0]
    boxes = getattr(r, "boxes", None)
    if boxes is None:
        return dets
    for box in boxes:
        xyxy = box.xyxy[0].cpu().numpy()  # x1,y1,x2,y2
        conf = float(box.conf[0].cpu().numpy())
        cls = int(box.cls[0].cpu().numpy())
        label = r.names.get(cls, str(cls))
        x0, y0, x1, y1 = map(int, xyxy.tolist())
        dets.append({"bbox": (x0, y0, x1, y1), "score": conf, "label": label})
    return dets


def refine_with_sam(predictor, frame_bgr, proposals: List[Dict[str,Any]], multimask: bool = False):
    """
    Given a SamPredictor (segment_anything.SamPredictor) and proposals (bboxes),
    return dict of objects keyed by incremental id (string) with:
      {mask: np.ndarray (HxW float32), confidence: float, label: str, bbox: (x,y,w,h)}
    """
    H, W = frame_bgr.shape[:2]
    out = {}
    idx = 1
    # ensure predictor set image (it should be already)
    # predictor.set_image expects RGB
    try:
        import cv2
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        predictor.set_image(rgb)
    except Exception:
        pass

    for p in proposals:
        x0, y0, x1, y1 = p["bbox"]
        # convert to SAM box format [x0,y0,x1,y1]
        box = np.array([[x0, y0, x1, y1]])
        try:
            masks, scores, logits = predictor.predict(box=box, multimask_output=multimask)
        except Exception:
            # fallback to using point center
            cx = (x0 + x1) // 2
            cy = (y0 + y1) // 2
            masks, scores, logits = predictor.predict(point_coords=np.array([[cx, cy]]), point_labels=np.array([1]), multimask_output=False)
        if len(masks) == 0:
            continue
        mask = masks[0].astype(np.float32)
        conf = float(scores[0]) if len(scores) > 0 else 1.0
        # produce bbox x,y,w,h from mask
        mask_bin = (mask > 0.5).astype("uint8")
        try:
            cnts, _ = cv2.findContours(mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts:
                bx, by, bw, bh = cv2.boundingRect(cnts[0])
            else:
                bx, by, bw, bh = x0, y0, x1-x0, y1-y0
        except Exception:
            bx, by, bw, bh = x0, y0, x1-x0, y1-y0

        out[str(idx)] = {
            "mask": mask,
            "confidence": conf,
            "label": p.get("label", "object"),
            "bbox": (int(bx), int(by), int(bw), int(bh)),
            "area": int((mask > 0.5).sum()),
        }
        idx += 1
    return out
