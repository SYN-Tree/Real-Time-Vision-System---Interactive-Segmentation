# tools/download_models.py
import os
import sys
import hashlib
from pathlib import Path
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from requests.adapters import HTTPAdapter, Retry
import time
from typing import Dict, List, Tuple

MODELS = {
    "sam_vit_b_01ec64.pth": {
        "url": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth",
        "sha256": None,
    },
    "yolov8x.pt": {
        "url": "https://github.com/ultralytics/assets/releases/download/v8.1.0/yolov8x.pt",
        "sha256": None,
    },
    "mobile_sam.pt": {
        "url": "https://github.com/ChaoningZhang/MobileSAM/raw/master/weights/mobile_sam.pt",
        "sha256": None,
    },
    "yolov8n.pt": {
        "url": "https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt",
        "sha256": None,
    },
}

OUT_DIR = Path(__file__).parents[1] / "models"
OUT_DIR.mkdir(exist_ok=True)

def sha256sum(path: Path, chunk_size=8192):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()

def requests_session_with_retries(retries=3, backoff_factor=0.3, status_forcelist=(500,502,504)):
    s = requests.Session()
    retry = Retry(total=retries, backoff_factor=backoff_factor, status_forcelist=status_forcelist, allowed_methods=frozenset(['GET']))
    adapter = HTTPAdapter(max_retries=retry)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    return s

def download_single(name: str, cfg: dict, force: bool=False, max_retries=3, chunk_size=64*1024) -> Tuple[str, bool, str]:
    url = cfg["url"]
    expected_sha = cfg.get("sha256")
    out_path = OUT_DIR / name
    part_path = OUT_DIR / f"{name}.part"

    if out_path.exists() and not force:
        if expected_sha:
            try:
                if sha256sum(out_path).lower() == expected_sha.lower():
                    return (name, True, "exists (hash ok)")
            except Exception:
                pass
        else:
            return (name, True, "exists")

    sess = requests_session_with_retries(retries=max_retries)
    last_exc = None

    for attempt in range(1, max_retries+1):
        try:
            with sess.get(url, stream=True, timeout=30) as r:
                r.raise_for_status()
                total = r.headers.get("Content-Length")
                total = int(total) if total and total.isdigit() else None

                with tqdm(total=total, unit='B', unit_scale=True, desc=name, leave=True) as pbar:
                    with open(part_path, "wb") as f:
                        for chunk in r.iter_content(chunk_size=chunk_size):
                            if chunk:
                                f.write(chunk)
                                pbar.update(len(chunk))

            # move part -> final
            if part_path.exists():
                os.replace(part_path, out_path)

            # verify sha if provided
            if expected_sha:
                actual = sha256sum(out_path)
                if actual.lower() != expected_sha.lower():
                    out_path.unlink(missing_ok=True)
                    raise RuntimeError(f"SHA mismatch for {name}")

            return (name, True, "downloaded")
        except Exception as exc:
            last_exc = exc
            time.sleep(1.0 * attempt)
            try:
                if part_path.exists():
                    part_path.unlink()
            except Exception:
                pass
            continue

    return (name, False, f"failed: {last_exc}")

def download_many(names: List[str], force: bool=False, workers: int=3) -> Dict[str, Tuple[bool,str]]:
    to_download = {n: MODELS[n] for n in names if n in MODELS}
    results = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(download_single, n, cfg, force): n for n,cfg in to_download.items()}
        for fut in as_completed(futures):
            n = futures[fut]
            try:
                name, ok, msg = fut.result()
                results[name] = (ok, msg)
            except Exception as e:
                results[n] = (False, f"exception: {e}")
    return results

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="*", help="Model filenames to download")
    p.add_argument("--force", action="store_true")
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    to_dl = args.models if args.models else list(MODELS.keys())
    res = download_many(to_dl, force=args.force, workers=args.workers)
    print("\nResults:")
    for k,v in res.items():
        print(k, v)
