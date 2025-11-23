# src/visualizer.py
import cv2
import numpy as np
import streamlit as st
from pathlib import Path
import random

# ---------------- color utilities ----------------
def get_color_for_id(obj_id: int):
    random.seed(int(obj_id) * 9973)
    return tuple(int(x) for x in np.random.choice(range(40, 230), size=3))

# ---------------- heatmap overlay ----------------
def overlay_heatmap(frame, mask_scores, alpha=0.5):
    if mask_scores is None:
        return frame
    h, w = frame.shape[:2]
    mask_resized = cv2.resize(mask_scores.astype(np.float32), (w, h))
    mn = mask_resized.min()
    ptp = float(np.ptp(mask_resized)) if hasattr(np, "ptp") else float(mask_resized.max() - mask_resized.min())
    if ptp <= 1e-8:
        mask_norm = np.zeros_like(mask_resized)
    else:
        mask_norm = (mask_resized - mn) / (ptp + 1e-8)
    heatmap = cv2.applyColorMap((mask_norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
    blended = cv2.addWeighted(frame, 1 - alpha, heatmap, alpha, 0)
    return blended

# ---------------- overlay semantic mask or float mask ----------------
def overlay_mask(frame, mask, color=(0,255,0), alpha=0.5):
    """
    frame: BGR uint8
    mask: HxW float [0..1] or binary
    """
    if mask is None:
        return frame
    H, W = frame.shape[:2]
    mask_resized = cv2.resize(mask.astype(np.float32), (W, H)) if mask.shape != (H, W) else mask.astype(np.float32)
    mask_bin = (mask_resized > 0.5).astype(np.uint8)
    colored = np.zeros_like(frame, dtype=np.uint8)
    colored[:, :, 0] = (mask_bin * color[0]).astype(np.uint8)
    colored[:, :, 1] = (mask_bin * color[1]).astype(np.uint8)
    colored[:, :, 2] = (mask_bin * color[2]).astype(np.uint8)
    out = cv2.addWeighted(frame, 1 - alpha, colored, alpha, 0)
    return out

# ---------------- semantic colorize: map integer labels to colors ----------------
SEM_PALETTE = (np.random.RandomState(42).randint(0, 255, size=(256, 3))).astype(np.uint8)

def semantic_colorize(mask):
    """
    mask: HxW continuous or integer index.
    If mask is continuous (float), it will be quantized into 8 buckets.
    Returns: HxW x3 BGR uint8
    """
    if mask is None:
        return None
    if mask.dtype != np.int32 and mask.dtype != np.int64:
        # quantize float mask
        q = np.clip((mask * 255).astype(np.uint8), 0, 255)
        labels = q // 32  # 8 buckets
    else:
        labels = mask.astype(np.int32)
    h, w = labels.shape[:2]
    out = np.zeros((h, w, 3), dtype=np.uint8)
    for val in np.unique(labels):
        out[labels == val] = SEM_PALETTE[val % 256]
    return out

# ---------------- legend builder ----------------
def build_legend_from_sam_objects(objects):
    """
    Normalize SAM objects into legend data.
    Expects dict: id -> meta
    """
    if not objects:
        return {}
    legend = {}
    for obj_id, meta in objects.items():
        color = meta.get("color", get_color_for_id(obj_id))
        legend[obj_id] = {
            "label": meta.get("label", "Object"),
            "color": color,
            "confidence": float(meta.get("confidence", 0.0)),
            "avg_confidence": float(meta.get("avg_confidence", meta.get("confidence", 0.0))),
            "bbox": meta.get("bbox", (0,0,0,0)),
            "area": int(meta.get("area", 0)),
            "last_seen": meta.get("last_seen", "-"),
        }
    return legend

# ---------------- draw legend (sidebar + overlay) ----------------
def draw_object_legend(objects, sidebar=True, overlay_frame=None):
    if objects is None:
        return overlay_frame
    if sidebar:
        st.sidebar.markdown("### 🧍 Active Objects")
        if len(objects) == 0:
            st.sidebar.info("No active objects detected yet.")
        for obj_id, m in objects.items():
            color_hex = '#%02x%02x%02x' % (m["color"][0], m["color"][1], m["color"][2])
            st.sidebar.markdown(
                f"""
                <div style="border-left:6px solid {color_hex};padding:6px;margin-bottom:6px;border-radius:4px;background-color:rgba(255,255,255,0.02)">
                    <b style="color:{color_hex}">{m['label'].title()}</b><br>
                    <small>ID:</small> <b>{obj_id}</b><br>
                    <small>Conf:</small> {m['confidence']:.2f} | <small>Avg:</small> {m['avg_confidence']:.2f}<br>
                    <small>Pixels:</small> {m['area']:,}<br>
                    <small>Last seen:</small> {m['last_seen']}
                </div>
                """, unsafe_allow_html=True
            )
    if overlay_frame is not None:
        overlay = overlay_frame.copy()
        for obj_id, m in objects.items():
            x, y, w, h = m.get("bbox", (0,0,0,0))
            color = tuple(int(c) for c in m.get("color", (0,255,0)))
            label = f"{m.get('label','Object')} (ID {obj_id}) | {m.get('confidence',0.0)*100:.1f}%"
            cv2.rectangle(overlay, (x,y), (x+w, y+h), color, 2)
            cv2.putText(overlay, label, (x, max(6,y-6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)
        return overlay
    return overlay_frame
