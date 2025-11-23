# ===== file: src/baseline.py =====
import numpy as np
import cv2
import torch

class BaselineSegmenter:
    """
    Baseline segmentation using torchvision DeepLabV3 if available, else MediaPipe SelfieSegmentation.
    """

    def __init__(self, device='cpu'):
        self.device = 'cuda' if torch.cuda.is_available() and device == 'cuda' else 'cpu'
        self.use_torch = False
        try:
            import torchvision
            from torchvision import models, transforms
            try:
                weights = models.segmentation.DeepLabV3_ResNet50_Weights.DEFAULT
                self.model = models.segmentation.deeplabv3_resnet50(weights=weights)
            except Exception:
                self.model = models.segmentation.deeplabv3_resnet50(pretrained=True)
            self.model.to(self.device).eval()
            self.transforms = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((256, 256)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
            self.use_torch = True
            print("✅ Using DeepLabV3 baseline (torchvision).")
        except Exception as e:
            print("⚠️ Torchvision DeepLabV3 unavailable, falling back to MediaPipe SelfieSegmentation.", e)
            try:
                import mediapipe as mp
                self.mp_selfie = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=1)
                self.use_torch = False
                print("✅ MediaPipe SelfieSegmentation initialized.")
            except Exception as ex:
                print("❌ No baseline available (torchvision nor mediapipe).", ex)
                self.mp_selfie = None

    def predict(self, frame_bgr):
        """Return mask probabilities HxW float32."""
        if self.use_torch:
            h, w = frame_bgr.shape[:2]
            inp = self.transforms(frame_bgr).unsqueeze(0).to(self.device)
            with torch.no_grad():
                out = self.model(inp)['out']  # [1, C, H', W']
                out_np = out.squeeze(0).cpu().numpy()
                mask = np.max(out_np, axis=0)
                mask = (mask - mask.min()) / (mask.max() - mask.min() + 1e-8)
                mask = cv2.resize(mask.astype(np.float32), (w, h))
            return mask.astype(np.float32)
        else:
            if self.mp_selfie is None:
                h, w = frame_bgr.shape[:2]
                return np.zeros((h, w), dtype=np.float32)
            img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            res = self.mp_selfie.process(img_rgb)
            if not hasattr(res, 'segmentation_mask') or res.segmentation_mask is None:
                h, w = frame_bgr.shape[:2]
                return np.zeros((h, w), dtype=np.float32)
            return res.segmentation_mask.astype(np.float32)
