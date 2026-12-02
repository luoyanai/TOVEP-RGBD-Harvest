"""Localize close-ups in the rack frame using background features outside the upper fruit pair."""
import cv2
import numpy as np

from .io import open_video, read_rgb


def _features(gray, sift):
    keypoints, descriptors = sift.detectAndCompute(gray, None)
    if descriptors is None:
        return np.empty((0, 2), np.float32), np.empty((0, 128), np.float32)
    positions = np.asarray([point.pt for point in keypoints], np.float32)
    return positions, np.sqrt(descriptors / np.maximum(descriptors.sum(axis=1, keepdims=True), 1e-8))


def _background_mask(rgb):
    hue, sat, value = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    red = (((hue < 13) | (hue > 171)) & (sat > 80) & (value > 70)).astype(np.uint8)
    radius = max(3, round(max(rgb.shape[:2]) * .021))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1, 2*radius+1))
    return (1-cv2.dilate(red,kernel))*255


def _outside_boxes(uv, boxes):
    keep = np.ones(len(uv), bool)
    for x, y, right, bottom in boxes:
        keep &= (uv[:, 0] < x) | (uv[:, 0] > right) | (uv[:, 1] < y) | (uv[:, 1] > bottom)
    return keep


def _project_boxes(T, K, envelopes):
    boxes = []
    for points in envelopes:
        projected = (points @ T[:3,:3].T + T[:3,3]) @ K.T
        if np.all(projected[:,2]>0):
            pixels = projected[:,:2] / projected[:, 2:]
            boxes.append([*(pixels.min(axis=0)-4), *(pixels.max(axis=0)+4)])
    return np.asarray(boxes)


def _landmarks(a, b, sift, K, T_ba, scale, boxes_a, boxes_b):
    points, descriptors = _features(a, sift)
    outside = _outside_boxes(points/scale, boxes_a)
    points = points[outside].reshape(-1, 1, 2)
    descriptors = descriptors[outside]
    if len(points) < 30:
        return np.empty((0, 3)), descriptors[:0]
    options = dict(winSize=(27, 27), maxLevel=4)
    moved, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, points, None, **options)
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(b, a, moved, None, **options)
    reliable = ((ok[:, 0] > 0) & (reverse[:, 0] > 0) & _outside_boxes(moved[:, 0]/scale, boxes_b) &
                (np.linalg.norm(back[:, 0] - points[:, 0], axis=1) < 1.4))
    uv_a, uv_b = points[reliable, 0]/scale, moved[reliable, 0]/scale
    if len(uv_a) < 30:
        return np.empty((0, 3)), descriptors[:0]
    P_a, P_b = K @ np.eye(3, 4), K @ T_ba[:3]
    hom = cv2.triangulatePoints(P_a, P_b, uv_a.T, uv_b.T)
    valid_w = abs(hom[3]) > 1e-8
    xyz = (hom[:3, valid_w] / hom[3, valid_w]).T
    second = xyz @ T_ba[:3, :3].T + T_ba[:3, 3]
    proj_a, proj_b = xyz @ K.T, second @ K.T
    error = np.maximum(np.linalg.norm(proj_a[:, :2]/proj_a[:, 2:] - uv_a[valid_w], axis=1),
                       np.linalg.norm(proj_b[:, :2]/proj_b[:, 2:] - uv_b[valid_w], axis=1))
    keep = (error < .9) & (xyz[:, 2] > 7) & (xyz[:, 2] < 31) & (second[:, 2] > 0)
    return xyz[keep], descriptors[reliable][valid_w][keep]


def _fit_pose(xyz, uv, K, width, height):
    if len(xyz) < 10:
        return None
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        xyz, uv, K, None, iterationsCount=30000, reprojectionError=2.7,
        confidence=.999, flags=cv2.SOLVEPNP_AP3P)
    if not ok or inliers is None or len(inliers) < 10:
        return None
    ids = inliers.ravel()
    rvec, tvec = cv2.solvePnPRefineLM(xyz[ids], uv[ids], K, None, rvec, tvec)
    rotation = cv2.Rodrigues(rvec)[0]
    camera = np.eye(4)
    camera[:3, :3], camera[:3, 3] = rotation, tvec[:, 0]
    predicted, _ = cv2.projectPoints(xyz[ids], rvec, tvec, K, None)
    err = np.linalg.norm(predicted[:, 0] - uv[ids], axis=1)
    cells = len(np.unique(np.floor(uv[ids] * [6/width, 6/height]), axis=0))
    if cells < 4 or np.median(err) > 2.1 or np.any((xyz[ids] @ rotation.T + tvec.ravel())[:, 2] <= 0):
        return None
    return camera, ids, float(np.median(err)), cells


def _background_bundle(frames, rgb_masks, schedule, group, results, fixed, K):
    """Bundle adjust local tracks against fixed rack points; reserve separate test tracks."""
    if len(group) < 4:
        return
    n = len(group)
    mid = int(group[n//2])
    mask = rgb_masks[mid].copy()
    for box in results[mid]["excluded_fruit_boxes_query"]:
        lo, hi = np.asarray(box).reshape(2,2).round().astype(int)
        cv2.rectangle(mask, lo, hi, 0, -1)
    for p in fixed[mid][1]:
        cv2.circle(mask, tuple(np.rint(p).astype(int)), 6, 0, -1)
    p = cv2.goodFeaturesToTrack(frames[mid], 1600, .009, 6, mask=mask, blockSize=5)
    if p is None:
        return
    measurements = {mid: p[:, 0].copy()}
    valid = np.ones(len(p), bool)
    pos = schedule.index(mid)
    for seg in (schedule[:pos][::-1], schedule[pos+1:]):
        prior, tracked = mid, p.copy()
        for i in seg:
            qs, ok, _ = cv2.calcOpticalFlowPyrLK(frames[prior], frames[i], tracked, None, winSize=(23,23), maxLevel=3)
            back, rev, _ = cv2.calcOpticalFlowPyrLK(frames[i], frames[prior], qs, None, winSize=(23,23), maxLevel=3)
            valid &= (ok[:, 0] != 0) & (rev[:, 0] != 0) & (np.linalg.norm(back[:, 0]-tracked[:, 0], axis=1) < .65)
            tracked, prior = qs, i
            if i in group:
                q = qs[:, 0]
                measurements[i] = q.copy()
                valid &= _outside_boxes(q, results[i]["excluded_fruit_boxes_query"])
                h, w = frames[i].shape
                x, y = np.rint(q).astype(int).T
                valid &= (x > 2) & (x < w-3) & (y > 2) & (y < h-3)
                valid &= rgb_masks[i][np.clip(y, 0, h-1), np.clip(x, 0, w-1)] > 0
    if valid.sum() < 35:
        return
    obs = np.stack([measurements[i][valid] for i in group]).astype(float)
    cams = np.stack([results[i]["T_camera_rack"] for i in group])
    def triangulate(cameras, measured):
        hom = cv2.triangulatePoints(K @ cameras[0, :3], K @ cameras[-1, :3], measured[0].T, measured[-1].T)
        return (hom[:3]/hom[3]).T
    def project(T, xyz):
        y = xyz @ T[:3, :3].T + T[:3, 3]
        return y, (y @ K.T)[:, :2]/y[:, 2:]
    xyz = triangulate(cams, obs)
    errors = np.stack([np.linalg.norm(project(T, xyz)[1]-q, axis=1) for T,q in zip(cams,obs)])
    eligible = np.isfinite(xyz).all(axis=1) & (xyz[:, 2]>6) & (xyz[:, 2]<35) & (np.max(errors, axis=0)<15)
    obs, xyz = obs[:, eligible], xyz[eligible]
    if len(xyz) < 35:
        return
    test = np.arange(len(xyz)) % 5 == 0
    test_obs = obs[:,test].copy()
    obs, xyz = obs[:, ~test], xyz[~test]
    def jacobian(T, points, measured, weight):
        yy, uv = project(T,points)
        x,y,z = yy.T
        deriv = np.zeros((len(x),2,3))
        deriv[:,0,0],deriv[:,1,1] = K[0,0]/z, K[1,1]/z
        deriv[:,0,2],deriv[:,1,2] = -K[0,0]*x/z**2,-K[1,1]*y/z**2
        motion = np.zeros((len(x),3,6))
        motion[:,0,1],motion[:,0,2],motion[:,1,0] = z,-y,-z
        motion[:,1,2],motion[:,2,0],motion[:,2,1] = x,y,-x
        motion[:,:,3:] = np.eye(3)
        residual = uv-measured
        mag = np.linalg.norm(residual,axis=1)
        scale = np.sqrt(weight*np.minimum(1.,1.8/np.maximum(mag,1e-10)))
        return ((deriv@motion)*scale[:,None,None],
                (deriv@T[:3,:3])*scale[:,None,None],residual*scale[:,None])
    def loss(Ts, points):
        value=0.
        for j,i in enumerate(group):
            for X,U,wt in ((points,obs[j],1.),(*fixed[i],1.)):
                err=np.linalg.norm(project(Ts[j],X)[1]-U,axis=1)
                value+=wt*np.sum(np.where(err<1.8,.5*err**2,1.8*(err-.9)))
        return value
    last=loss(cams,xyz)
    for _ in range(16):
        m=len(xyz)
        A=np.zeros((6*n,6*n)); b=np.zeros(6*n)
        C=np.zeros((m,3,3)); f=np.zeros((m,3)); cross=np.zeros((m,3,6*n))
        for j,i in enumerate(group):
            sl=slice(6*j,6*j+6)
            cam,pt,res=jacobian(cams[j],xyz,obs[j],1.)
            A[sl,sl] += np.einsum("mki,mkj->ij",cam,cam)
            b[sl] -= np.einsum("mki,mk->i",cam,res)
            cross[:,:,sl] = np.einsum("mki,mkj->mij",pt,cam)
            C += np.einsum("mki,mkj->mij",pt,pt)
            f -= np.einsum("mki,mk->mi",pt,res)
            cam,_,res=jacobian(cams[j],*fixed[i],1.)
            A[sl,sl] += np.einsum("mki,mkj->ij",cam,cam)
            b[sl] -= np.einsum("mki,mk->i",cam,res)
        C += np.eye(3)*1e-6
        inv=np.linalg.inv(C)
        left=cross.transpose(0,2,1) @ inv
        S=A-(left @ cross).sum(axis=0)
        bc=b-np.einsum("mik,mk->i",left,f)
        delta=np.linalg.solve(S+np.eye(6*n)*1e-4,bc)
        dx=np.einsum("mij,mj->mi",inv,f-cross@delta)
        accepted=False
        for scale in (1.,.5,.25,.1):
            proposed=cams.copy()
            for j,step in enumerate(delta.reshape(n,6)*scale):
                dR=cv2.Rodrigues(step[:3])[0]
                proposed[j,:3]=dR @ cams[j,:3]
                proposed[j,:3,3]+=step[3:]
            updated=xyz+scale*dx
            score=loss(proposed,updated)
            if score < last:
                cams,xyz=proposed,updated
                previous,last=last,score
                accepted=previous-last>1e-5
                break
        if not accepted:
            break
    test_xyz=triangulate(cams,test_obs)
    hold=np.stack([np.linalg.norm(project(T,test_xyz)[1]-q,axis=1) for T,q in zip(cams,test_obs)])
    if not np.isfinite(hold).all() or np.median(hold[1:-1])>1.6:
        return
    # Choose the example by image location, independently of its residual.
    image_center = np.array(frames[mid].shape[::-1]) / 2
    anchor = int(np.argmin(np.linalg.norm(test_obs[n//2] - image_center, axis=1)))
    fit_errors = [np.linalg.norm(project(T,fixed[i][0])[1]-fixed[i][1],axis=1) for i,T in zip(group,cams)]
    if any(np.median(err)>2.4 for err in fit_errors):
        return
    for j,i in enumerate(group):
        results[i].update(T_camera_rack=cams[j].tolist(), background_inliers=int((fit_errors[j]<2.7).sum()),
                          background_median_error_px=float(np.median(fit_errors[j])),
                          local_background_tracks=len(xyz),unused_background_tracks=len(test_xyz),
                          unused_background_checks_median_px=float(np.median(hold[1:-1])),
                          unused_background_frame_median_px=float(np.median(hold[j])),
                          independent_background_example_px=test_obs[j,anchor].tolist(),
                          independent_background_example_error_px=float(hold[j,anchor]))


def _shared_background(cap, results, measured, raw_matches, K, size, envelopes):
    """Reobserve the same rack landmarks across each short close-up sequence."""
    if len(measured) < 2:
        return
    width, height = size
    ids = sorted(results)
    groups = np.split(ids, np.flatnonzero(np.diff(ids) > 75) + 1)
    for group in groups:
        if len(group) < 2:
            continue
        sources = [i for i in group if i in measured]
        if len(sources)<2:
            continue
        schedule = sorted(set(group.tolist()) | set(range(int(group[0]), int(group[-1]), 4)))
        frames, masks = {}, {}
        for i in schedule:
            rgb = read_rgb(cap, i, max(width, height))
            frames[i] = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            if i in group:
                masks[i] = _background_mask(rgb)
        accumulated = {i: [measured[i]] if i in measured else [] for i in group}
        opts = dict(winSize=(25, 25), maxLevel=3)
        for source in sources:
            location = schedule.index(source)
            for segment in (schedule[location+1:], schedule[:location][::-1]):
                xyz, uv = measured[source]
                previous = source
                for current in segment:
                    if abs(current-source) > 90 or len(uv) < 4:
                        break
                    original = uv.astype(np.float32).reshape(-1, 1, 2)
                    tracked, status, _ = cv2.calcOpticalFlowPyrLK(
                        frames[previous], frames[current], original, None, **opts)
                    back, reverse, _ = cv2.calcOpticalFlowPyrLK(
                        frames[current], frames[previous], tracked, None, **opts)
                    good = ((status[:, 0] > 0) & (reverse[:, 0] > 0) &
                            (np.linalg.norm(original[:, 0]-back[:, 0], axis=1) < .55))
                    xyz, uv = xyz[good], tracked[good, 0]
                    previous = current
                    if current in accumulated:
                        accumulated[current].append((xyz, uv))
        fixed = {}
        for i in group:
            parts = accumulated[i]
            if not parts:
                continue
            pts, uv = np.vstack([p[0] for p in parts]), np.vstack([p[1] for p in parts])
            # Multiple measurements of one map corner contribute once to RANSAC.
            _, unique = np.unique(np.round(pts*50).astype(int), axis=0, return_index=True)
            pts, uv = pts[unique], uv[unique]
            cv2.setRNGSeed(618 + int(i))
            if results[i]["ok"]:
                T0 = np.asarray(results[i]["T_camera_rack"])
            else:
                provisional = _fit_pose(pts, uv, K, width, height)
                if provisional is None:
                    continue
                T0 = provisional[0]
            boxes = _project_boxes(T0,K,envelopes)
            if len(boxes) != len(envelopes):
                continue
            background_only = _outside_boxes(uv, boxes)
            pts, uv = pts[background_only], uv[background_only]
            n_direct=0
            if i in raw_matches:
                original_xyz, original_uv = raw_matches[i]
                projection=(original_xyz @ T0[:3,:3].T + T0[:3,3]) @ K.T
                residual=np.linalg.norm(projection[:,:2]/projection[:,2:]-original_uv,axis=1)
                agree=(residual<3.) & _outside_boxes(original_uv,boxes)
                n_direct=int(agree.sum())
                pts=np.vstack([pts,original_xyz[agree]])
                uv=np.vstack([uv,original_uv[agree]])
                _, distinct=np.unique(np.round(pts*50).astype(int),axis=0,return_index=True)
                pts,uv=pts[distinct],uv[distinct]
            outside = _outside_boxes(uv, boxes)
            pts, uv = pts[outside], uv[outside]
            cv2.setRNGSeed(618 + int(i))
            refined = _fit_pose(pts, uv, K, width, height)
            if refined is None:
                continue
            T, inliers, error, cells = refined
            fixed[i] = (pts[inliers], uv[inliers])
            if len(inliers) < results[i].get("background_inliers",0) or cells < 4:
                continue
            results[i].pop("reason",None)
            results[i].update(ok=True,direct_inliers=n_direct,
                              T_camera_rack=T.tolist(), background_inliers=len(inliers),
                              background_median_error_px=error, occupied_grid_cells=cells,
                              excluded_query_xyxy=boxes[0].tolist(),excluded_fruit_boxes_query=boxes.tolist(),
                              background_matches_after_tracking=len(pts))
        verified = [i for i in group if i in fixed and results[i]["ok"]]
        if len(verified) >= 4:
            _background_bundle(frames, masks, schedule, verified, results, fixed, K)


def localize_close_views(video, ref, partner, K, image_size_wh, T_ba, frame_ids):
    """Return rack-to-camera transforms. The reference exclusion is specific to the 3 s rack map.

    Coordinates in outputs and reprojection diagnostics use the map image size.
    Camera translations and landmarks use the 90-to-103 baseline as length unit.
    """
    K, T_ba = np.asarray(K, dtype=float), np.asarray(T_ba, dtype=float)
    width, height = map(int, image_size_wh)
    if T_ba.shape == (3, 4):
        T_ba = np.vstack([T_ba, [0, 0, 0, 1]])
    if K.shape != (3, 3) or T_ba.shape != (4, 4) or abs(np.linalg.norm(T_ba[:3, 3])-1) > .02:
        raise ValueError("Expected map K and a reference-to-partner unit baseline transform")
    # Fruit and adjacent connecting material annotated in the map reference.
    # Bounds also cover the shared calyx regions in the overlapping pairs.
    regions = np.array([[385,263,461,352,14,17], [461,241,511,313,12.5,19],
                        [421,399,463,463,16.7,17.9], [113,494,166,564,12.1,13.1],
                        [484,559,540,644,13,21], [335,643,370,700,17.,18.],
                        [294,698,375,772,15.6,17.2]])
    boxes_a = regions[:,:4] * [width/540, height/960, width/540, height/960]
    envelopes = []
    for bounds, depths in zip(boxes_a, regions[:,4:]):
        corners = np.asarray([[x,y,1.] for x in bounds[::2] for y in bounds[1::2]])
        rays = corners @ np.linalg.inv(K).T
        envelopes.append(np.vstack([rays*z for z in depths]))
    boxes_b = _project_boxes(T_ba, K, envelopes)
    cap = open_video(video)
    def frame(index):
        rgb = read_rgb(cap, int(index), 1920)
        if rgb is None:
            raise ValueError(f"Cannot read frame {index}")
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    try:
        a, b = frame(ref), frame(partner)
        scale = a.shape[0] / height
        sift = cv2.SIFT_create(24000, contrastThreshold=.018)
        xyz, desc = _landmarks(a, b, sift, K, T_ba, scale, boxes_a, boxes_b)
        if len(xyz) < 30:
            return {int(i): dict(ok=False, reason="insufficient map landmarks") for i in frame_ids}
        matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=6), dict(checks=128))
        cv2.setRNGSeed(420)
        matcher.add([desc])
        matcher.train()
        results, measured, raw_matches = {}, {}, {}
        for index in frame_ids:
            index = int(index)
            q, emb = _features(frame(index), sift)
            result = dict(ok=False, reason="insufficient distributed background correspondences")
            results[index] = result
            if len(q) < 10:
                continue
            pairs = matcher.knnMatch(emb, k=2)
            unique = sorted((m.distance/n.distance, m.queryIdx, m.trainIdx) for m, n in pairs
                            if m.distance < .85 * n.distance)
            used_xyz, used_uv, matches = set(), set(), []
            for _, qi, di in unique:
                # SIFT can emit several orientations at one physical corner.
                akey = tuple((xyz[di]*50).round().astype(int))
                bkey = tuple(np.rint(q[qi]/scale).astype(int))
                if akey not in used_xyz and bkey not in used_uv:
                    used_xyz.add(akey)
                    used_uv.add(bkey)
                    matches.append((qi, di))
            if len(matches) < 10:
                continue
            qi, di = np.asarray(matches).T
            pts, uv = xyz[di], q[qi]/scale
            raw_matches[index] = pts,uv
            cv2.setRNGSeed(420 + index)
            first = _fit_pose(pts, uv, K, width, height)
            if first is None:
                continue
            T = first[0]
            boxes = _project_boxes(T,K,envelopes)
            if len(boxes) != len(boxes_a):
                continue
            outside = _outside_boxes(uv,boxes)
            cv2.setRNGSeed(420 + index)
            final = _fit_pose(pts[outside], uv[outside], K, width, height)
            if final is None:
                continue
            transform, ids, residual, cells = final
            measured[index] = pts[outside][ids], uv[outside][ids]
            results[index] = dict(
                ok=True, T_camera_rack=transform.tolist(), background_inliers=len(ids),
                background_median_error_px=residual, occupied_grid_cells=cells,
                map_landmark_count=len(xyz), query_match_count=int(outside.sum()),
                excluded_reference_xyxy=boxes_a[0].tolist(), excluded_query_xyxy=boxes[0].tolist(),
                excluded_fruit_boxes_query=boxes.tolist())
        _shared_background(cap, results, measured, raw_matches, K, (width, height), envelopes)
        return results
    finally:
        cap.release()
