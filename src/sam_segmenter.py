# src/sam_segmenter.py
import torch
import numpy as np
import cv2
from segment_anything import sam_model_registry, SamPredictor
from src.object_classifier import ObjectClassifier
from src.visualizer import get_color_for_id, overlay_heatmap

class SAMSegmenter:
    def __init__(self, device="cpu"):
        self.device = device if torch.cuda.is_available() else "cpu"
        model_type = "vit_b"
        checkpoint = "models/sam_vit_b_01ec64.pth"
        print(f"📦 Loading SAM model: {model_type}")
        try:
            self.sam = sam_model_registry[model_type](checkpoint=checkpoint)
            self.predictor = SamPredictor(self.sam)
            self.predictor.model.to(self.device)
        except Exception as e:
            # If checkpoint missing, allow fallback: predictor None
            print("⚠️ SAM init failed:", e)
            self.sam = None
            self.predictor = None

        self.image_set = False
        self.last_image = None  # RGB np array stored for classifier use
        self.objects = {}
        self.next_id = 1
        self.classifier = ObjectClassifier(device=self.device)
        self.last_scores = None

    def set_image(self, frame_bgr):
        """Frame_bgr: BGR np.uint8"""
        if self.predictor is None:
            raise RuntimeError("SAM predictor not initialized (missing weights).")
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        self.predictor.set_image(rgb)
        self.last_image = rgb
        self.image_set = True

    def segment_point(self, x, y):
        """Segment the object containing the point (x,y). Returns binary mask float32 HxW."""
        if not self.image_set or self.predictor is None:
            raise RuntimeError("Call set_image() before segment_point().")

        pts = np.array([[x, y]])
        labels = np.array([1])
        masks, scores, logits = self.predictor.predict(point_coords=pts, point_labels=labels, multimask_output=False)
        mask = masks[0].astype(np.float32)
        score = float(scores[0])
        self.last_scores = logits[0] if logits is not None else None

        # classify
        try:
            label = self.classifier.classify(self.last_image, mask)
        except Exception:
            label = "object"

        # compute bbox, area
        x0, y0, w, h = cv2.boundingRect((mask > 0.5).astype(np.uint8))
        area = int(np.sum(mask > 0.5))

        obj_id = self.next_id
        self.next_id += 1

        self.objects[obj_id] = {
            "label": label,
            "mask": mask,
            "confidence": score,
            "avg_confidence": score,
            "bbox": (x0, y0, w, h),
            "area": area,
            "color": get_color_for_id(obj_id),
            "last_seen": "-",
        }

        return mask

    def overlay_results(self, frame_bgr, show_heatmap=False):
        """
        Draw all stored objects on frame_bgr (BGR) and optionally apply heatmap.
        Returns (overlay_bgr, objects_dict).
        """
        out = frame_bgr.copy()
        H, W = out.shape[:2]
        for obj_id, meta in self.objects.items():
            mask = meta.get("mask")
            if mask is None:
                continue
            if mask.shape != (H, W):
                mask = cv2.resize(mask.astype(np.float32), (W, H))
            color = meta.get("color", (0,255,0))
            colored = np.zeros_like(out, dtype=np.uint8)
            colored[:, :, 0] = (mask > 0.5).astype(np.uint8) * int(color[0])
            colored[:, :, 1] = (mask > 0.5).astype(np.uint8) * int(color[1])
            colored[:, :, 2] = (mask > 0.5).astype(np.uint8) * int(color[2])
            out = cv2.addWeighted(out, 1.0, colored, 0.45, 0)

        if show_heatmap and self.last_scores is not None:
            out = overlay_heatmap(out, self.last_scores)

        return out, self.objects
