"""
Generates a visual demo video showing how the UI works
without needing a real webcam or manual recording.
"""

import cv2
import numpy as np
from src.visualizer import draw_object_legend, build_legend_from_sam_objects


WIDTH, HEIGHT = 1280, 720
FPS = 24
OUT = "demo_ui.mp4"


def make_frame(text, bg=(20, 20, 20)):
    frame = np.full((HEIGHT, WIDTH, 3), bg, dtype=np.uint8)
    y0 = 200
    for i, line in enumerate(text.split("\n")):
        cv2.putText(
            frame,
            line,
            (80, y0 + i * 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.5,
            (255, 255, 255),
            3,
            cv2.LINE_AA,
        )
    return frame


def fake_webcam_frame():
    """Generate fake webcam RGB frame."""
    img = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    cv2.rectangle(img, (300, 150), (900, 550), (255, 255, 255), 4)
    cv2.putText(img, "Fake Webcam Feed", (350, 380),
                cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 2)
    return img


def fake_overlay():
    """Simulates overlay mask on webcam frame."""
    img = fake_webcam_frame()
    mask = np.zeros((HEIGHT, WIDTH), float)
    cv2.circle(mask, (600, 350), 120, 1.0, -1)

    colored = img.copy()
    colored[:, :, 1] = (mask * 255).astype(np.uint8)

    return cv2.addWeighted(img, 0.6, colored, 0.4, 0)


def add_legend(frame):
    """Adds a mock SAM-style legend overlay."""
    mock_objects = {
        1: {
            "label": "person",
            "confidence": 0.95,
            "avg_confidence": 0.91,
            "area": 20000,
            "bbox": (320, 180, 300, 350),
            "color": (50, 200, 50),
            "last_seen": "frame #20"
        },
        2: {
            "label": "keyboard",
            "confidence": 0.82,
            "avg_confidence": 0.78,
            "area": 4800,
            "bbox": (720, 400, 250, 150),
            "color": (50, 120, 255),
            "last_seen": "frame #20"
        }
    }

    legend = build_legend_from_sam_objects(mock_objects)
    return draw_object_legend(legend, sidebar=False, overlay_frame=frame)


def main():
    writer = cv2.VideoWriter(OUT, cv2.VideoWriter_fourcc(*'mp4v'), FPS, (WIDTH, HEIGHT))

    # Intro
    writer.write(make_frame("Real-Time Vision System\nInteractive Segmentation\n(SAM + YOLO + Heatmaps)"))

    # Modes
    writer.write(make_frame("Mode 1:\nImage Upload"))
    writer.write(make_frame("Mode 2:\nWebcam Live Segmentation"))

    # Fake webcam
    writer.write(fake_webcam_frame())

    # Fake overlay
    ovr = fake_overlay()
    writer.write(ovr)

    # Overlay with legend
    legend_frame = add_legend(ovr.copy())
    writer.write(legend_frame)

    # Outro
    writer.write(make_frame("End of Demo\nGenerated Automatically"))

    writer.release()
    print(f"🎬 Demo video saved → {OUT}")


if __name__ == "__main__":
    main()
