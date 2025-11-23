# src/tracker.py
import time
import numpy as np
import cv2

class TrackedObject:
    def __init__(self, obj_id, mask, prompt, last_frame_idx):
        self.id = obj_id
        self.mask = mask.astype(np.float32)  # HxW float 0..1
        self.prompt = prompt  # e.g., (x,y) or box
        self.last_seen = last_frame_idx
        self.age = 0
        self.score = None  # optional SAM confidence

class OpticalFlowTracker:
    """
    Simple optical-flow based tracker + SAM recheck.
    Uses OpenCV Farneback to compute dense flow and warp masks forward.
    Periodically calls a SAMSegmenter instance to re-segment when needed.
    """

    def __init__(self, sam_segmenter=None, recheck_interval=10):
        """
        sam_segmenter: instance with methods set_image(frame) and segment_point(x,y) -> mask (HxW float)
        recheck_interval: run SAM recheck every N frames for each object
        """
        self.sam = sam_segmenter
        self.objects = {}  # id -> TrackedObject
        self.next_id = 1
        self.prev_gray = None
        self.prev_frame = None
        self.frame_idx = 0
        self.recheck_interval = recheck_interval

    def reset(self):
        self.objects = {}
        self.next_id = 1
        self.prev_gray = None
        self.prev_frame = None
        self.frame_idx = 0

    def add_object(self, mask, prompt):
        oid = self.next_id
        self.next_id += 1
        self.objects[oid] = TrackedObject(oid, mask, prompt, self.frame_idx)
        return oid

    def remove_object(self, oid):
        if oid in self.objects:
            del self.objects[oid]

    def warp_mask_with_flow(self, mask, flow):
        # mask: HxW float32; flow: HxW x 2
        h, w = mask.shape
        # compute mapping coordinates
        grid_x, grid_y = np.meshgrid(np.arange(w), np.arange(h))
        map_x = (grid_x + flow[...,0]).astype(np.float32)
        map_y = (grid_y + flow[...,1]).astype(np.float32)
        warped = cv2.remap(mask.astype(np.float32), map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        return warped

    def step(self, frame_bgr):
        """
        Call per-frame. Returns merged mask HxW and per-object overlay info.
        - frame_bgr: current BGR frame (H x W x 3)
        """
        self.frame_idx += 1
        h,w = frame_bgr.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        if self.prev_gray is None:
            self.prev_gray = gray.copy()
            self.prev_frame = frame_bgr.copy()
            # return initial masks (just objects' current masks)
            merged = np.zeros((h,w), dtype=np.float32)
            for o in self.objects.values():
                merged = np.clip(merged + cv2.resize(o.mask, (w,h)), 0, 1)
            return merged, self.objects

        # compute dense optical flow (Farneback)
        flow = cv2.calcOpticalFlowFarneback(self.prev_gray, gray,
                                            None,
                                            pyr_scale=0.5, levels=3, winsize=15,
                                            iterations=3, poly_n=5, poly_sigma=1.2, flags=0)

        # warp each object mask forward
        merged = np.zeros((h,w), dtype=np.float32)
        for oid, tobj in list(self.objects.items()):
            # resize stored mask to current frame size if needed
            mask_prev = cv2.resize(tobj.mask, (w,h)) if tobj.mask.shape != (h,w) else tobj.mask
            warped = self.warp_mask_with_flow(mask_prev, flow)
            # optionally threshold small values
            warped = np.clip(warped, 0, 1)

            # SAM recheck every N frames
            if self.sam is not None and ((self.frame_idx - tobj.last_seen) % self.recheck_interval == 0):
                # set sam image and propose a prompt location (centroid of warped mask)
                try:
                    self.sam.set_image(frame_bgr)
                    M = (warped > 0.5).astype(np.uint8)
                    ys, xs = np.nonzero(M)
                    if len(xs) > 0:
                        cx = int(xs.mean()); cy = int(ys.mean())
                        sam_mask = self.sam.segment_point(cx, cy)
                        # merge: take confidence-weighted average (simple)
                        merged_mask = np.clip(0.6*sam_mask + 0.4*warped, 0, 1)
                        tobj.mask = cv2.resize(merged_mask, (tobj.mask.shape[1], tobj.mask.shape[0])) if tobj.mask.shape != merged_mask.shape else merged_mask
                    else:
                        # no pixels, keep warped
                        tobj.mask = warped
                except Exception as e:
                    # SAM failed — keep warped
                    tobj.mask = warped
            else:
                # update tracked mask
                tobj.mask = warped

            tobj.last_seen = self.frame_idx
            merged = np.clip(merged + tobj.mask, 0, 1)

        # update prev frame
        self.prev_gray = gray.copy()
        self.prev_frame = frame_bgr.copy()
        return merged, self.objects
