# ===== file: src/pipeline.py =====
import time
import cv2
import numpy as np
import torch
from .baseline import BaselineSegmenter
from .refinement import ConvLSTMRefiner
from .eval import overlay_mask


class SegmentationPipeline:
    """Pipeline that runs baseline segmentation and optional temporal refinement."""

    def __init__(self, device='cuda', use_refinement=False, refinement_weights=None):
        self.device = device
        self.baseline = BaselineSegmenter(device=device)
        self.use_refinement = use_refinement
        self.refiner = None

        # Load refinement model if requested
        if use_refinement:
            self.refiner = ConvLSTMRefiner(in_channels=1, hidden_dim=32).to(device)
            if refinement_weights:
                self.refiner.load_state_dict(torch.load(refinement_weights, map_location=device))
            self.refiner.eval()

    def process_video(self, input_path, output_path, debug=False):
        """Run segmentation on an input video and write output with overlaid masks."""
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open input video: {input_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

        prev_masks = []
        frame_idx = 0
        frame_count = 0
        total_time = 0.0

        print(f"Processing video: {input_path}")
        print(f"Resolution: {w}x{h}, FPS: {fps:.2f}")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            t0 = time.time()

            # --- 1. Baseline segmentation ---
            baseline_mask = self.baseline.predict(frame)  # HxW float32
            refined_mask = baseline_mask

            # --- 2. Temporal refinement ---
            if self.use_refinement:
                prev_masks.append(baseline_mask)
                if len(prev_masks) > 4:
                    prev_masks.pop(0)

                if len(prev_masks) >= 2:
                    seq = np.stack(prev_masks, axis=0)  # [T, H, W]
                    with torch.no_grad():
                        inp = (
                            torch.from_numpy(seq)
                            .unsqueeze(0)
                            .unsqueeze(2)
                            .float()
                            .to(self.device)
                        )  # [1, T, 1, H, W]
                        out = self.refiner(inp)  # [1, 1, H, W]
                        refined_mask = torch.sigmoid(out).squeeze().cpu().numpy()

            # --- 3. Overlay mask and write frame ---
            out_frame = overlay_mask(frame, refined_mask)
            writer.write(out_frame)

            # --- 4. Timing and progress ---
            t1 = time.time()
            total_time += (t1 - t0)
            frame_idx += 1
            frame_count += 1

            # Print progress every 30 frames
            if frame_idx % 30 == 0:
                avg_latency = total_time / frame_idx
                avg_fps = frame_idx / total_time if total_time > 0 else 0
                print(f"Processed {frame_idx} frames "
                      f"({frame_idx / fps:.1f} sec) | "
                      f"Avg Latency: {avg_latency:.3f}s | "
                      f"FPS: {avg_fps:.2f}")

        cap.release()
        writer.release()

        avg_latency = total_time / frame_idx if frame_idx > 0 else 0
        avg_fps = frame_idx / total_time if total_time > 0 else 0

        print(f"\n✅ Done! Processed {frame_idx} frames.")
        print(f"📈 Average Latency: {avg_latency:.3f}s | FPS: {avg_fps:.2f}")
        print(f"🎥 Output saved to: {output_path}")
