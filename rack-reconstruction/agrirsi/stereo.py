"""Add stereo surface samples in the reference camera's baseline units."""
import cv2
import numpy as np


def densify(a, b, scene):
    h, w = a.shape[:2]
    K, R, t = (np.asarray(scene[k], dtype=np.float64) for k in ("K", "R_ba", "t_ba"))
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
        K, None, K, None, (w, h), R, t, flags=cv2.CALIB_ZERO_DISPARITY, alpha=.4)
    vertical = abs(P2[1, 3]) > abs(P2[0, 3])
    axis = 1 if vertical else 0
    images, valid, sparse = [], [], []
    for rgb, rot, proj, pix in [(a, R1, P1, scene["uv_a"]), (b, R2, P2, scene["uv_b"])]:
        mx, my = cv2.initUndistortRectifyMap(K, None, rot, proj, (w, h), cv2.CV_32FC1)
        rect = cv2.remap(rgb, mx, my, cv2.INTER_LINEAR)
        mask = (mx >= 2) & (mx < w - 2) & (my >= 2) & (my < h - 2)
        images.append(np.ascontiguousarray(rect.transpose(1, 0, 2) if vertical else rect))
        valid.append(mask.T if vertical else mask)
        uv = cv2.undistortPoints(np.asarray(pix, dtype=float).reshape(-1, 1, 2),
                                 K, None, R=rot, P=proj)[:, 0]
        sparse.append(uv)
    disp = sparse[0][:, axis] - sparse[1][:, axis]
    both = np.isfinite(disp)
    for uv in sparse:
        both &= (uv[:, 0] >= 0) & (uv[:, 0] < w-1) & (uv[:, 1] >= 0) & (uv[:, 1] < h-1)
    if both.sum() < 18 or np.mean(valid[0] & valid[1]) < .12:
        return dict(ok=False, reason="too little rectified overlap")
    low, high = np.percentile(disp[both], [2, 98])
    minimum = int(np.floor(low)) - 6
    n = max(16, int(np.ceil((high + 6 - minimum) / 16)) * 16)
    if n > min(256, images[0].shape[1] // 2):
        return dict(ok=False, reason="disparity interval too broad for pair")
    gray = [cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) for img in images]

    def match(left, right, first):
        matcher = cv2.StereoSGBM_create(minDisparity=first, numDisparities=n,
            blockSize=5, P1=8*25, P2=32*25, disp12MaxDiff=1, uniquenessRatio=12,
            speckleWindowSize=70, speckleRange=2, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
        return matcher.compute(left, right).astype(np.float32) / 16

    left = match(gray[0], gray[1], minimum)
    reverse_min = -minimum - n + 1
    right = match(gray[1], gray[0], reverse_min)
    yy, xx = np.indices(left.shape)
    other = np.rint(xx - left).astype(int)
    matchable = (other >= 0) & (other < left.shape[1])
    other = other.clip(0, left.shape[1]-1)
    reverse = right[yy, other]
    texture = cv2.absdiff(gray[0], cv2.GaussianBlur(gray[0], (7, 7), 1.5)).astype(np.float32)
    good = (valid[0] & valid[1][yy, other] & matchable & (left >= minimum) &
            (reverse >= reverse_min) & (np.abs(left + reverse) <= .8) &
            (cv2.blur(texture, (7, 7)) >= 1.3) & (np.abs(left) >= 1.5))
    if vertical:
        left = np.ascontiguousarray(left.T)
        good = good.T
    cloud_rect = cv2.reprojectImageTo3D(left, Q)
    xyz = cloud_rect @ R1
    z = xyz[:, :, 2]
    zmin, zmax = np.percentile(np.asarray(scene["points"])[:, 2], [1, 99])
    good = good & np.isfinite(xyz).all(axis=2) & (z > .7*zmin) & (z < 1.4*zmax)
    # Require agreement with sparse two-view landmarks before exporting the surface.
    uv = np.rint(sparse[0][both]).astype(int)
    supported = good[uv[:, 1], uv[:, 0]]
    if supported.sum() < 12:
        return dict(ok=False, reason="too few independent sparse depth comparisons")
    sparse_z = np.asarray(scene["points"])[both, 2][supported]
    dense_z = z[uv[supported, 1], uv[supported, 0]]
    err = float(np.median(np.abs(dense_z / sparse_z - 1)))
    if err > .15 or good.sum() < 1000:
        return dict(ok=False, reason="surface depth check failed", median_relative_error=err)
    ys, xs = np.nonzero(good)
    step = max(1, int(np.ceil(len(xs) / 40000)))
    ys, xs = ys[::step], xs[::step]
    texture_rgb = images[0].transpose(1, 0, 2) if vertical else images[0]
    scene["surface_points"] = xyz[ys, xs]
    scene["surface_colors"] = texture_rgb[ys, xs]
    return dict(ok=True, point_count=len(xs), relative_to_sparse_median_error=err,
                sparse_comparisons=int(supported.sum()), consistency_px=.8,
                source="rectified semi-global matching with left-right consistency")
