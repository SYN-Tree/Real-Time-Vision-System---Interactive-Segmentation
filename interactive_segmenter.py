# interactive_segmenter.py
import numpy as np
import cv2
from src.baseline import BaselineSegmenter
from src.sam_segmenter import SAMSegmenter
from src.visualizer import overlay_heatmap, overlay_mask as viz_overlay_mask, semantic_colorize
from src.visualizer import get_color_for_id
from src.auto_detector import refine_with_sam, proposals_from_yolo  # keep these in your src/
import warnings

warnings.filterwarnings("ignore")

class InteractiveSegmenter:
    """
    Single high-level wrapper used per context (image or live).
    Contains BaselineSegmenter and SAMSegmenter instances, plus helper utilities.
    """
    def __init__(self, device='cuda'):
        self.device = device
        self.model = BaselineSegmenter(device=device)
        # SAM segmenter (lazy init inside SAMSegmenter)
        try:
            self.sam = SAMSegmenter(device=device)
        except Exception:
            # If SAM weights missing or unavailable, sampler will try to lazy-init later
            self.sam = None

        self.current_image = None   # BGR
        self.mask = None            # baseline mask (HxW float)
        self.objects = {}           # object dict (populated by SAM)
        self.next_id = 1

    # ---------------- Image loader / baseline ----------------
    def load_image(self, image, apply_refiner=False, show_heatmap=False):
        """Load PIL image, compute baseline mask and return overlay BGR."""
        self.current_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        self.mask = self.model.predict(self.current_image)
        # ensure sam context if available
        try:
            if self.sam:
                self.sam.set_image(self.current_image)
        except Exception:
            pass
        overlay = viz_overlay_mask(self.current_image, self.mask)
        # heatmap
        if show_heatmap and getattr(self.sam, "last_scores", None) is not None:
            overlay = overlay_heatmap(overlay, self.sam.last_scores)
        return overlay

    # ---------------- Click-based refinement ----------------
    def add_point(self, x, y, mode='add'):
        """Call SAM to refine at clicked point (x,y) on current_image."""
        if self.current_image is None:
            return None

        if self.sam is None:
            # try to lazy init
            try:
                self.sam = SAMSegmenter(device=self.device)
            except Exception:
                return None

        if not self.sam.image_set:
            self.sam.set_image(self.current_image)

        mask = self.sam.segment_point(x, y)
        if mask is None:
            return None

        if self.mask is None:
            self.mask = mask
        else:
            if mode == 'add':
                self.mask = np.clip(self.mask + mask, 0, 1)
            else:
                self.mask = np.clip(self.mask - mask, 0, 1)

        # update overlay
        overlay = viz_overlay_mask(self.current_image, self.mask)
        return overlay

    # ---------------- Auto detect YOLO -> SAM ----------------
    def auto_detect_and_refine(self, frame_bgr, conf_thresh=0.35, show_heatmap=False):
        """
        Get proposals (YOLO) and refine each with SAM. Store results in self.objects.
        Returns overlay (BGR).
        """
        # 1) proposals
        try:
            proposals = proposals_from_yolo(frame_bgr, conf_thresh=conf_thresh)
        except Exception:
            proposals = []

        if len(proposals) == 0:
            self.objects = {}
            return viz_overlay_mask(frame_bgr, np.zeros(frame_bgr.shape[:2], dtype=np.float32))

        # ensure sam
        if self.sam is None:
            try:
                self.sam = SAMSegmenter(device=self.device)
            except Exception:
                self.objects = {}
                return viz_overlay_mask(frame_bgr, np.zeros(frame_bgr.shape[:2], dtype=np.float32))

        # refine proposals with SAM helper (refine_with_sam should return dict of objs)
        try:
            objs = refine_with_sam(self.sam.predictor, frame_bgr, proposals, multimask=False)
        except Exception:
            objs = {}

        # normalise metadata
        new_objs = {}
        for k, v in objs.items():
            oid = int(k) if str(k).isdigit() else self.next_id
            if not str(k).isdigit():
                self.next_id += 1
            color = v.get("color", get_color_for_id(oid))
            label = v.get("label", "object")
            confidence = float(v.get("confidence", 0.0))
            mask = v.get("mask")
            area = int(np.sum(mask > 0.5)) if mask is not None else 0
            bbox = v.get("bbox", (0,0,0,0))
            new_objs[oid] = {
                "label": label,
                "mask": mask,
                "confidence": confidence,
                "avg_confidence": confidence,
                "area": area,
                "bbox": bbox,
                "color": color,
                "last_seen": "-",
            }

        self.objects = new_objs

        # merged visualization (confidence-weighted)
        H, W = frame_bgr.shape[:2]
        merged = np.zeros((H, W), dtype=np.float32)
        for oid, meta in self.objects.items():
            m = meta.get("mask")
            if m is None:
                continue
            if m.shape != (H, W):
                m = cv2.resize(m.astype(np.float32), (W, H))
            merged = np.maximum(merged, m * meta.get("confidence", 1.0))

        overlay = viz_overlay_mask(frame_bgr, merged)

        # attach sam predictor image & last_scores for heatmap if possible
        try:
            self.sam.set_image(frame_bgr)
        except Exception:
            pass

        if show_heatmap and getattr(self.sam, "last_scores", None) is not None:
            overlay = overlay_heatmap(overlay, self.sam.last_scores)

        return overlay

    # ---------------- Utilities ----------------
    def overlay_mask(self, frame, mask, color=(0,255,0), alpha=0.5):
        """Convenience wrapper that uses the visualizer overlay_mask implementation."""
        return viz_overlay_mask(frame, mask)

    def semantic_colorize(self, mask):
        """Return RGB colorized semantic map from baseline mask (expects 0..N floats)"""
        return semantic_colorize(mask)
