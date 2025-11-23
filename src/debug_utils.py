# ===== file: src/debug_utils.py =====
import time
import logging
from contextlib import contextmanager

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("seg_debug")

@contextmanager
def time_block(name: str, log=True):
    t0 = time.time()
    try:
        yield
    finally:
        dt = time.time() - t0
        if log:
            logger.info(f"[TIMING] {name}: {dt:.3f}s")
