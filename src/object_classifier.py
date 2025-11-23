# src/object_classifier.py
import numpy as np
import cv2
import torch
import torchvision.transforms as T
from torchvision import models
from pathlib import Path

YOLO_WEIGHTS = Path("models/yolov8n.pt")

class ObjectClassifier:
    def __init__(self, device='cpu'):
        self.device = torch.device('cuda' if torch.cuda.is_available() and device == 'cuda' else 'cpu')
        self.use_yolo = False
        self.yolo = None

        try:
            from ultralytics import YOLO
            weights = str(YOLO_WEIGHTS) if YOLO_WEIGHTS.exists() else "yolov8n.pt"
            self.yolo = YOLO(weights)
            self.use_yolo = True
        except Exception:
            self.use_yolo = False

        # fallback classifier
        self.net = models.mobilenet_v3_small(weights="IMAGENET1K_V1").to(self.device)
        self.net.eval()
        self.preprocess = T.Compose([
            T.ToPILImage(),
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225])
        ])
        # ImageNet labels
        try:
            import requests
            labels_url = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
            self.labels = requests.get(labels_url, timeout=5).text.strip().split("\n")
        except Exception:
            self.labels = [f"Class{i}" for i in range(1000)]

    def classify(self, frame_bgr, mask):
        """
        frame_bgr: np.ndarray HxWx3 BGR
        mask: float array HxW (0..1)
        """
        if mask is None:
            return "unknown"

        # Crop bounding box around mask
        mask_bin = (mask > 0.5).astype("uint8")
        if mask_bin.sum() == 0:
            return "unknown"
        x, y, w, h = cv2.boundingRect(mask_bin)
        crop = frame_bgr[y:y+h, x:x+w]
        if crop.size == 0:
            return "unknown"

        # Try YOLO (object detector) first
        if self.use_yolo:
            try:
                res = self.yolo(crop, imgsz=320, verbose=False)
                if len(res) and hasattr(res[0], "boxes") and len(res[0].boxes.xyxy) > 0:
                    clsid = int(res[0].boxes.cls[0].cpu().numpy())
                    return res[0].names.get(clsid, "object")
            except Exception:
                pass

        # Fallback: MobileNetv3 ImageNet
        img = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        try:
            inp = self.preprocess(img).unsqueeze(0).to(self.device)
            with torch.no_grad():
                out = self.net(inp).softmax(1).cpu().numpy()
            idx = int(out.argmax())
            return self.labels[idx]
        except Exception:
            return "object"
