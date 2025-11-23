# src/dataset.py
import os
from PIL import Image
import numpy as np
from torch.utils.data import Dataset
import torch

class DAVISDataset(Dataset):
    """
    DAVIS-style dataset loader.
    - Accepts these layouts:
        data/davis/JPEGImages/480p/<sequence>/*.jpg
        data/davis/Annotations/480p/<sequence>/*.png
      OR
        data/davis/JPEGImages/<sequence>/*.jpg
        data/davis/Annotations/<sequence>/*.png
      OR
        data/davis/JPEGImages/1080p/...
    - Creates sliding windows of length `sequence_length`.
    """

    def __init__(self, root, sequence_length=4, img_size=(256, 256)):
        super().__init__()
        self.root = root
        self.seq_len = sequence_length
        self.img_size = img_size
        self.sequences = []

        # discover candidates for image & annotation roots
        jpeg_root = os.path.join(root, "JPEGImages")
        ann_root = os.path.join(root, "Annotations")

        if not os.path.isdir(jpeg_root) or not os.path.isdir(ann_root):
            raise FileNotFoundError(f"Expected DAVIS folders under {root} (JPEGImages/, Annotations/)")

        # prefer 480p, then 1080p, then flat
        for sub in ("480p", "1080p", ""):
            j_candidate = os.path.join(jpeg_root, sub) if sub else jpeg_root
            a_candidate = os.path.join(ann_root, sub) if sub else ann_root
            if os.path.isdir(j_candidate) and os.path.isdir(a_candidate):
                jpeg_root = j_candidate
                ann_root = a_candidate
                self._detected_sub = sub or "flat"
                break

        # collect sequences (each sequence is a subfolder)
        for seq_name in sorted(os.listdir(jpeg_root)):
            imgs_dir = os.path.join(jpeg_root, seq_name)
            ann_dir = os.path.join(ann_root, seq_name)
            if not os.path.isdir(imgs_dir) or not os.path.isdir(ann_dir):
                continue

            frames = sorted([f for f in os.listdir(imgs_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))])
            if len(frames) < self.seq_len:
                continue

            # sliding windows
            for i in range(len(frames) - self.seq_len + 1):
                self.sequences.append((imgs_dir, ann_dir, i))

        if not self.sequences:
            raise RuntimeError(f"No valid sequences found in {root}. Checked: {jpeg_root} and {ann_root}")

        # Diagnostics
        print(f"✅ DAVISDataset initialized. Root: {root}")
        print(f"   Detected layout: {self._detected_sub}")
        print(f"   Found {len(self.sequences)} frame sequences (seq_len={self.seq_len})")
        # show example
        example = self.sequences[0]
        print(f"   Example sequence folder: {example[0]}")

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        imgs_dir, ann_dir, start = self.sequences[idx]
        imgs = []
        masks = []
        frame_names = sorted([f for f in os.listdir(imgs_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))])

        for j in range(start, start + self.seq_len):
            fn = frame_names[j]
            img = Image.open(os.path.join(imgs_dir, fn)).convert("RGB").resize(self.img_size)
            mask_path = os.path.join(ann_dir, fn.rsplit(".", 1)[0] + ".png")
            if not os.path.exists(mask_path):
                # try matching other extensions
                candidates = [fn.rsplit(".",1)[0] + ext for ext in (".png", ".jpg")]
                found = False
                for c in candidates:
                    p = os.path.join(ann_dir, c)
                    if os.path.exists(p):
                        mask_path = p
                        found = True
                        break
                if not found:
                    raise FileNotFoundError(f"Mask not found for frame {fn} in {ann_dir}")

            m = Image.open(mask_path).convert("L").resize(self.img_size)

            img = np.array(img).transpose(2, 0, 1) / 255.0
            m = (np.array(m) > 127).astype("float32")
            imgs.append(img)
            masks.append(m[None])

        imgs = np.stack(imgs, axis=0)   # T x C x H x W
        masks = np.stack(masks, axis=0) # T x 1 x H x W

        return {
            "images": torch.from_numpy(imgs).float(),
            "masks": torch.from_numpy(masks).float()
        }
