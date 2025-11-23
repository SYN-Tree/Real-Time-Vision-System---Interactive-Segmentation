# run_app.py
import streamlit as st
from PIL import Image
import numpy as np
import cv2
import time
import threading
from pathlib import Path
import psutil

# local imports
from interactive_segmenter import InteractiveSegmenter
from src.visualizer import (
    overlay_heatmap, draw_object_legend, build_legend_from_sam_objects, semantic_colorize
)
import tools.download_models as dltools

process = psutil.Process()

st.set_page_config(page_title="Interactive Segmentation System", layout="wide")
st.title("🧠 Real-Time Vision System: Interactive Segmentation")

st.markdown("""
Upload an image or run live webcam segmentation.  
Features: baseline segmentation (DeepLabV3/MediaPipe), SAM refinement, YOLOv8 (COCO) auto-detect,
confidence heatmaps, per-object instance colors, semantic colorization, and downloader.
""")

# ---------------- Sidebar controls ----------------
mode = st.sidebar.radio("Choose Mode", ["🖼️ Image Upload", "🎥 Webcam Live Segmentation"])
show_heatmap = st.sidebar.checkbox("🔥 Show SAM Confidence Heatmap", value=True)
show_legend = st.sidebar.checkbox("🧍 Show Object Legend", value=True)
semantic_mode = st.sidebar.checkbox("🧭 Semantic segmentation (baseline)", value=True)
instance_mode = st.sidebar.checkbox("🎯 Instance overlay (YOLO→SAM)", value=True)
auto_mode = st.sidebar.checkbox("🤖 Automatic Detection Mode (YOLO → SAM)", value=False)
auto_interval = st.sidebar.number_input("Auto detect every N frames", min_value=1, max_value=60, value=8)
use_conv_lstm = st.sidebar.checkbox("🌀 Use ConvLSTM Temporal Refiner (if trained)", value=False)

# Downloader UI (integrated)
st.sidebar.markdown("### 📦 Model Downloader")
available = list(dltools.MODELS.keys())
selected_models = {}
for name in available:
    checked = st.sidebar.checkbox(name, value=(name == "yolov8n.pt"))
    selected_models[name] = checked
force = st.sidebar.checkbox("Force re-download", value=False)
workers = st.sidebar.number_input("Download threads", min_value=1, max_value=8, value=3)

models_dir = Path("models")
models_dir.mkdir(exist_ok=True)

def start_download(names):
    def worker():
        res = dltools.download_many(names, force=force, workers=workers)
        st.session_state["download_results"] = res
        st.session_state["_downloader_running"] = False
    st.session_state["_downloader_running"] = True
    t = threading.Thread(target=worker, daemon=True)
    t.start()

if st.sidebar.button("⬇ Download selected models"):
    picked = [n for n, v in selected_models.items() if v]
    if not picked:
        st.sidebar.info("No models selected.")
    else:
        st.sidebar.info("Downloading in background... see console + Model status")
        start_download(picked)

# show model status
st.sidebar.markdown("#### Model status")
for name in dltools.MODELS.keys():
    p = models_dir / name
    ok = p.exists() or (p.with_suffix(p.suffix + ".part")).exists()
    info = f"({p.stat().st_size//(1024*1024)} MB)" if p.exists() else ""
    st.sidebar.write(f"{'✅' if ok else '⚠️'} {name} {info}")

if st.session_state.get("download_results"):
    st.sidebar.markdown("**Last download results**")
    for k, v in st.session_state["download_results"].items():
        st.sidebar.write(f"{k}: {v[0]} - {v[1]}")

# ---------------- Persistent segmented engines ----------------
# Use separate segmenters so upload image context does NOT leak into live webcam
if "seg_image" not in st.session_state:
    try:
        st.session_state.seg_image = InteractiveSegmenter(device="cpu")
    except Exception as e:
        st.error(f"Failed to init image segmenter: {e}")
        st.stop()

if "seg_live" not in st.session_state:
    try:
        st.session_state.seg_live = InteractiveSegmenter(device="cpu")
    except Exception as e:
        st.error(f"Failed to init live segmenter: {e}")
        st.stop()

# ---------------- IMAGE UPLOAD MODE ----------------
if mode == "🖼️ Image Upload":
    seg = st.session_state.seg_image

    uploaded = st.file_uploader("Upload an image (jpg/png)", type=["jpg", "jpeg", "png"])
    if uploaded:
        pil = Image.open(uploaded).convert("RGB")
        frame_bgr = np.array(pil)[:, :, ::-1]
        overlay = seg.load_image(pil, apply_refiner=use_conv_lstm, show_heatmap=show_heatmap)

        # semantic baseline overlay (if requested)
        if semantic_mode and hasattr(seg, "mask") and seg.mask is not None:
            try:
                sem = seg.semantic_colorize(seg.mask)
                overlay = cv2.addWeighted(frame_bgr, 0.45, sem, 0.55, 0)
            except Exception:
                pass

        # legend / instance overlay if SAM produced objects
        if show_legend and getattr(seg, "objects", None):
            legend = build_legend_from_sam_objects(seg.objects)
            overlay = draw_object_legend(legend, sidebar=True, overlay_frame=overlay)

        st.image(overlay[:, :, ::-1], caption="Upload Mode: segmentation", use_column_width=True)

        st.markdown("### ✍️ Click to refine (SAM)")
        from streamlit_drawable_canvas import st_canvas
        canvas = st_canvas(
            fill_color="#00FF0088",
            stroke_width=12,
            stroke_color="#00FF00",
            background_image=Image.fromarray(overlay[:, :, ::-1]),
            update_streamlit=True,
            height=overlay.shape[0],
            width=overlay.shape[1],
            drawing_mode="point",
            key="upload_canvas",
        )

        if canvas and canvas.json_data and canvas.json_data.get("objects"):
            last = canvas.json_data["objects"][-1]
            x, y = int(last["left"]), int(last["top"])
            seg.sam.set_image(frame_bgr)
            seg.add_point(x, y, mode="add")
            overlay, objs = seg.sam.overlay_results(frame_bgr, show_heatmap=show_heatmap)
            if show_legend:
                legend = build_legend_from_sam_objects(objs)
                overlay = draw_object_legend(legend, sidebar=True, overlay_frame=overlay)
            st.image(overlay[:, :, ::-1], caption="Refined with SAM", use_column_width=True)

# ---------------- WEBCAM LIVE MODE ----------------
else:
    seg = st.session_state.seg_live

    st.subheader("🎥 Live Webcam Segmentation")
    run = st.checkbox("Start Webcam", key="webcam_toggle")
    pause = st.checkbox("⏸ Pause Feed", key="pause_feed")
    stframe = st.empty()
    click_mode = st.sidebar.radio("Refinement Mode", ["Add region", "Remove region"])
    click_color = "#00FF00" if click_mode == "Add region" else "#FF0000"
    fps_buf = []

    if run:
        cap = cv2.VideoCapture(0)
        st.sidebar.success("🟢 Webcam active — running segmentation...")
        frame_idx = 0

        while run and st.session_state.get("webcam_toggle", True):
            if st.session_state.get("pause_feed", False):
                # pause loop (light sleep) but still show memory metric
                mem = process.memory_info().rss / (1024**2)
                st.sidebar.metric("💾 Memory (MB)", f"{mem:.1f}")
                time.sleep(0.1)
                continue

            t0 = time.time()
            ret, frame = cap.read()
            if not ret:
                st.warning("Webcam not available")
                break

            # baseline semantic prediction
            baseline_mask = seg.model.predict(frame)
            overlay = seg.overlay_mask(frame, baseline_mask)

            # semantic overlay (if requested)
            if semantic_mode:
                try:
                    sem = seg.semantic_colorize(baseline_mask)
                    overlay = cv2.addWeighted(frame, 0.45, sem, 0.55, 0)
                except Exception:
                    pass

            # auto-detect YOLO->SAM occasionally
            if auto_mode and (frame_idx % auto_interval == 0) and instance_mode:
                try:
                    overlay = seg.auto_detect_and_refine(frame, conf_thresh=0.35, show_heatmap=show_heatmap)
                except Exception as e:
                    st.sidebar.warning(f"Auto-detect failed: {e}")
            else:
                # keep SAM context and overlay SAM objects if present
                try:
                    seg.sam.set_image(frame)
                    if getattr(seg.sam, "objects", None):
                        overlay, objs = seg.sam.overlay_results(frame, show_heatmap=show_heatmap)
                    else:
                        objs = {}
                except Exception:
                    objs = {}

            # update legend and averages using seg.objects (auto-detect stores into seg.objects)
            if getattr(seg, "objects", None):
                for oid, meta in seg.objects.items():
                    prev = meta.get("avg_confidence", meta.get("confidence", 0.0))
                    meta["avg_confidence"] = prev * 0.85 + meta.get("confidence", 0.0) * 0.15
                    meta["last_seen"] = f"frame {frame_idx}"
                if show_legend:
                    legend = build_legend_from_sam_objects(seg.objects)
                    overlay = draw_object_legend(legend, sidebar=True, overlay_frame=overlay)

            stframe.image(overlay[:, :, ::-1], channels="RGB")

            # interactive canvas per frame
            from streamlit_drawable_canvas import st_canvas
            canvas_key = f"cam_canvas_{frame_idx}"
            canvas_result = st_canvas(
                fill_color=click_color + "88",
                stroke_width=14,
                stroke_color=click_color,
                background_image=Image.fromarray(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)),
                update_streamlit=True,
                height=overlay.shape[0],
                width=overlay.shape[1],
                drawing_mode="point",
                key=canvas_key,
            )

            if canvas_result and canvas_result.json_data and canvas_result.json_data.get("objects"):
                last = canvas_result.json_data["objects"][-1]
                x, y = int(last["left"]), int(last["top"])
                try:
                    seg.sam.set_image(frame)
                    seg.add_point(x, y, mode="add" if click_mode == "Add region" else "remove")
                except Exception as e:
                    st.sidebar.error(f"SAM click error: {e}")

            # metrics (FPS + memory)
            t1 = time.time()
            fps = 1.0 / (t1 - t0 + 1e-8)
            fps_buf.append(fps)
            if len(fps_buf) > 30:
                fps_buf.pop(0)
            st.sidebar.metric("📈 Live FPS", f"{np.mean(fps_buf):.2f}")
            mem = process.memory_info().rss / (1024**2)
            st.sidebar.metric("💾 Memory (MB)", f"{mem:.1f}")

            frame_idx += 1

        cap.release()
        st.session_state["webcam_toggle"] = False
