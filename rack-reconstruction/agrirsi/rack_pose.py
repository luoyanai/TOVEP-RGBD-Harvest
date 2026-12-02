"""Rack point-cloud IO and projection helpers for multiview validation."""
import cv2
import numpy as np


def read_cloud(path):
    with path.open("rb") as stream:
        header = []
        for line in stream:
            text = line.decode("ascii").strip()
            header.append(text)
            if text == "end_header":
                break
        if header[:2] != ["ply", "format ascii 1.0"] or header[-1] != "end_header":
            raise ValueError("Expected an ASCII rack PLY")
        size = int(next(x for x in header if x.startswith("element vertex ")).split()[-1])
        fields = [x.split()[-1] for x in header if x.startswith("property ")]
        values = np.loadtxt(stream, ndmin=2)
    if len(values) != size or not np.isfinite(values).all():
        raise ValueError("Invalid rack cloud")
    return (values[:, [fields.index(k) for k in ("x", "y", "z")]],
            values[:, [fields.index(k) for k in ("red", "green", "blue")]].astype(np.uint8))


def project(points, K):
    pix = np.asarray(points) @ K.T
    return pix[..., :2] / pix[..., 2:]


def front_vertices(points, K, size):
    ids = np.flatnonzero(points[:, 2] > 0)
    pix = project(points[ids], K)
    xy = np.rint(pix).astype(int)
    valid = ((xy[:, 0] >= 0) & (xy[:, 0] < size[0]) &
             (xy[:, 1] >= 0) & (xy[:, 1] < size[1]))
    ids, xy, pix = ids[valid], xy[valid], pix[valid]
    keys = xy[:, 0] + xy[:, 1] * size[0]
    order = np.lexsort((points[ids, 2], keys))
    keep = order[np.r_[True, np.diff(keys[order]) != 0]]
    return ids[keep], pix[keep], xy[keep]


def validation_landmarks(points, front, reference, K):
    ids, uv, xy = front
    gray = cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY)
    quality = cv2.cornerMinEigenVal(gray, 5)[xy[:, 1], xy[:, 0]]
    keys = xy[:, 0]//10 + ((gray.shape[1]+9)//10)*(xy[:, 1]//10)
    order = np.lexsort((-quality, keys))
    best = order[np.r_[True, np.diff(keys[order]) != 0]]
    best = best[quality[best] > .00015]
    return dict(K=K, points=points[ids[best]], uv_a=uv[best])


def quaternion_xyzw(rot):
    vector = cv2.Rodrigues(np.asarray(rot, dtype=float))[0].ravel()
    angle = np.linalg.norm(vector)
    if angle < 1e-12:
        return [0., 0., 0., 1.]
    return [*(np.sin(angle/2)*vector/angle).tolist(), float(np.cos(angle/2))]
