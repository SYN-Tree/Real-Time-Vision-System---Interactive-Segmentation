# ===== file: download_sam.py =====
import requests, os

# ✅ Updated correct URL path
url = "https://huggingface.co/spaces/ChaoningZhang/MobileSAM/resolve/main/weights/mobile_sam.pt"
out = "mobile_sam.pt"

# optional token if required
token = "Add Your Own Token Here"

print("📥 Downloading MobileSAM checkpoint from Hugging Face…")

headers = {"Authorization": f"Bearer {token}"}
r = requests.get(url, headers=headers, stream=True)
r.raise_for_status()

size = 0
with open(out, "wb") as f:
    for chunk in r.iter_content(chunk_size=8192):
        if chunk:
            f.write(chunk)
            size += len(chunk)

print(f"✅ Download complete: {out} ({size/1e6:.1f} MB)")
