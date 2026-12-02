"""Forward-backward verified feature correspondences for camera registration."""
import cv2
import numpy as np


def _flow(gray_a, gray_c, points):
    points = np.ascontiguousarray(points, dtype=np.float32).reshape(-1, 1, 2)
    opts = dict(winSize=(25, 25), maxLevel=3,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, .01))
    tracked, status, _ = cv2.calcOpticalFlowPyrLK(gray_a, gray_c, points, None, **opts)
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(gray_c, gray_a, tracked, None, **opts)
    xy = tracked.reshape(-1, 2)
    h, w = gray_c.shape
    good = ((status.ravel() != 0) & (reverse.ravel() != 0) &
            (np.linalg.norm(back[:, 0] - points[:, 0], axis=1) < 1.25) &
            (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h))
    return xy, good
