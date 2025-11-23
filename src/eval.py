"""
Evaluation helpers: mean IOU, temporal stability, and overlay mask visualization.
"""

import numpy as np
import cv2


def mean_iou(pred_mask, gt_mask, threshold=0.5):
    """
    Compute Mean Intersection over Union (IoU) between prediction and ground truth masks.

    Args:
        pred_mask (np.ndarray): Predicted mask, float or binary (HxW).
        gt_mask (np.ndarray): Ground truth mask, float or binary (HxW).
        threshold (float): Threshold to binarize the predicted mask.

    Returns:
        float: IoU score between 0 and 1.
    """
    if pred_mask.shape != gt_mask.shape:
        gt_mask = cv2.resize(gt_mask, (pred_mask.shape[1], pred_mask.shape[0]))

    p = (pred_mask >= threshold).astype(np.uint8)
    g = (gt_mask >= 0.5).astype(np.uint8)

    inter = np.logical_and(p, g).sum()
    union = np.logical_or(p, g).sum()

    if union == 0:
        # Both masks empty → define IoU as perfect
        return 1.0 if inter == 0 else 0.0
    return inter / union


def temporal_stability(iou_sequence):
    """
    Measure temporal stability of IoU across frames.

    Args:
        iou_sequence (list or np.ndarray): Sequence of IoU values across frames.

    Returns:
        float: Standard deviation of frame-to-frame IoU differences (lower = more stable).
    """
    iou_sequence = np.array(iou_sequence)
    if len(iou_sequence) < 2:
        return 0.0
    diffs = np.abs(np.diff(iou_sequence))
    return float(np.std(diffs))


def overlay_mask(frame, mask, color=(0, 255, 0), alpha=0.5):
    """
    Overlay a segmentation mask on top of the input frame.

    Args:
        frame (np.ndarray): Original frame (HxWx3, BGR uint8).
        mask (np.ndarray): Mask (HxW, float32, range 0–1).
        color (tuple): BGR color for overlay.
        alpha (float): Transparency (0 = transparent, 1 = solid).

    Returns:
        np.ndarray: Frame with overlay applied.
    """
    h, w = frame.shape[:2]
    mask_resized = cv2.resize(mask, (w, h))

    # Create a color overlay from the mask
    mask_rgb = np.zeros_like(frame)
    mask_rgb[:, :, 0] = int(color[0])  # Blue
    mask_rgb[:, :, 1] = int(color[1])  # Green
    mask_rgb[:, :, 2] = int(color[2])  # Red
    mask_rgb = (mask_resized[..., None] * mask_rgb).astype(np.uint8)

    # Blend original and mask
    out = cv2.addWeighted(frame, 1 - alpha, mask_rgb, alpha, 0)
    return out
