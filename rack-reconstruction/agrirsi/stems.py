"""Triangulate reviewed stem-like landmarks in the common rack coordinate frame."""
import hashlib
import csv
import json
import os
from pathlib import Path

import cv2
import numpy as np

from .io import open_video, read_rgb
from .pipeline import write_json
from .rack_pose import front_vertices, project, quaternion_xyzw, read_cloud, validation_landmarks
from .replay import _flow
from .stem_figure import render_stem_figure
from .targets import make_grasp_pose


def localize_views(video, reference, K, size, points, fruits, frame_ids):
    cap = open_video(video)
    try:
        gray_frames = {i: cv2.cvtColor(read_rgb(cap,i,max(size)),cv2.COLOR_RGB2GRAY)
                       for i in sorted(set([reference,*frame_ids]))}
        a = read_rgb(cap,reference,max(size))
    finally:
        cap.release()
    scene = validation_landmarks(points,front_vertices(points,K,size),a,K)
    xyz,uv = scene["points"],scene["uv_a"]
    keep = np.ones(len(uv),dtype=bool)
    for fruit in fruits:
        # Exclude the whole fruit, shoulder and connection neighborhood from camera fitting.
        for key in ("center_px","shoulder_px"):
            keep &= np.linalg.norm(uv-np.asarray(fruit[key]),axis=1)>42
    xyz,uv = xyz[keep],uv[keep]
    poses = {}
    for target_idx in frame_ids:
        # Small frame intervals permit chained optical flow; PnP is always against
        # the original 3D rack landmarks, so no sequence of relative poses is composed.
        n = max(1, int(np.ceil(abs(target_idx-reference)/12)))
        chain=np.rint(np.linspace(reference,target_idx,n+1)).astype(int).tolist()
        missing=[i for i in chain if i not in gray_frames]
        if missing:
            cap=open_video(video)
            try:
                for i in missing:
                    gray_frames[i]=cv2.cvtColor(read_rgb(cap,i,max(size)),cv2.COLOR_RGB2GRAY)
            finally:
                cap.release()
        world, tracked = xyz.copy(),uv.copy()
        for i,j in zip(chain,chain[1:]):
            if len(tracked)<20:
                break
            tracked,valid=_flow(gray_frames[i],gray_frames[j],tracked)
            tracked,world=tracked[valid],world[valid]
        if len(tracked)<20:
            poses[int(target_idx)] = dict(ok=False,reason="insufficient background matches")
            continue
        ok,r,t,ins=cv2.solvePnPRansac(world,tracked.astype(float),K,None,iterationsCount=350,
            reprojectionError=2.25, confidence=.999,flags=cv2.SOLVEPNP_EPNP)
        if not ok or ins is None or len(ins)<max(45,.50*len(tracked)):
            poses[int(target_idx)] = dict(ok=False,reason="camera could not be localized in rack frame")
            continue
        ids=ins.ravel()
        r,t=cv2.solvePnPRefineLM(world[ids],tracked[ids].astype(float),K,None,r,t)
        R=cv2.Rodrigues(r)[0]
        transform=np.eye(4)
        transform[:3]=np.column_stack([R,t])
        err=np.linalg.norm(project(world[ids]@R.T+t.ravel(),K)-tracked[ids],axis=1)
        poses[int(target_idx)]=dict(ok=True,T_camera_rack=transform.tolist(),
                                    background_inliers=len(ids),background_median_error_px=float(np.median(err)))
    return poses


def triangulate(P,Q,uv1,uv2):
    h=cv2.triangulatePoints(P,Q,np.array(uv1,dtype=float).reshape(2,1),
                            np.array(uv2,dtype=float).reshape(2,1))[:,0]
    if not np.isfinite(h).all() or abs(h[3]) < 1e-10:
        raise ValueError("Degenerate stem correspondence")
    return h[:3]/h[3]


def locate_one(annotation, ref, partner, K, T_ba, test_poses):
    measurements={int(i):list(uv) for i,uv in annotation["observations"].items()}
    row={**annotation,"stem_px":measurements.get(ref),"position_xyz":None,
         "T_rack_tool_candidate":None,"cutter_execution_verified":False}
    hidden = ref not in measurements
    detail = annotation.get("detail_frame")
    if detail in measurements:
        row["detail_stem_px"] = measurements[detail]
    fallback_status = ("close_2d" if hidden and "detail_stem_px" in row
                       else "occluded" if hidden else "visible_2d")
    i0,i1=annotation.get("build_frames",[ref,partner])
    all_poses={ref:dict(ok=True,T_camera_rack=np.eye(4).tolist()),
               partner:dict(ok=True,T_camera_rack=T_ba.tolist()),**test_poses}
    if not all(i in measurements and all_poses.get(i,{}).get("ok") for i in (i0,i1)):
        row.update(status=fallback_status,
                   reason="no attributable stem correspondence in both construction views")
        return row
    G,H=[np.array(all_poses[i]["T_camera_rack"]) for i in (i0,i1)]
    uv_a,uv_b=measurements[i0],measurements[i1]
    P,Q=K@G[:3],K@H[:3]
    xyz=triangulate(P,Q,uv_a,uv_b)
    xa,xb=[T[:3,:3]@xyz+T[:3,3] for T in (G,H)]
    ra,rb=[xyz+T[:3,:3].T@T[:3,3] for T in (G,H)]
    cosine=np.dot(ra,rb)/(np.linalg.norm(ra)*np.linalg.norm(rb))
    angle=float(np.rad2deg(np.arccos(np.clip(cosine,-1,1))))
    construction_errors=[float(np.linalg.norm(project(xa,K)-uv_a)),float(np.linalg.norm(project(xb,K)-uv_b))]
    checks=[]
    for i,observed in measurements.items():
        if i in (i0,i1):
            continue
        camera=all_poses[i]
        if not camera["ok"]:
            checks.append(dict(frame=i,observed_px=observed,ok=None,reason=camera["reason"]))
            continue
        transform=np.array(camera["T_camera_rack"])
        local=transform[:3,:3]@xyz+transform[:3,3]
        predicted=project(local,K)
        err=float(np.linalg.norm(predicted-observed))
        checks.append(dict(frame=i,observed_px=observed,projected_px=predicted.tolist(),
                           error_px=err,ok=bool(local[2]>0 and err<=3.0)))
    # Image-coordinate sensitivity only. Camera calibration and moving plants can add error.
    ab=np.r_[uv_a,uv_b]
    J=[]
    for k in range(4):
        step=np.eye(4)[k]*.25
        hi,lo=ab+step,ab-step
        J.append((triangulate(P,Q,hi[:2],hi[2:])-triangulate(P,Q,lo[:2],lo[2:]))/.5)
    row.update(build_frames=[i0,i1],parallax_deg=angle,construction_errors_px=construction_errors,held_out=checks,
               xyz_sigma_assuming_1px_independent_readout=np.linalg.norm(J,axis=0).tolist())
    identity_ok = True
    if "identity_check" in annotation:
        witness = annotation["identity_check"]
        obs = {int(i):p for i,p in witness["observations"].items()}
        wxyz = triangulate(P,Q,obs[i0],obs[i1])
        predicted = project(wxyz,K)
        error = float(np.linalg.norm(predicted-witness["reference_observed_px"]))
        # The silhouette tip identifies WHICH of two touching fruit is being
        # observed. Its apparent extremum shifts with viewpoint; score separation
        # from the adjacent fruit independently of the stem-point residual gate.
        competitor=np.asarray(witness["neighbour_tip_px"])
        gap=float(np.linalg.norm(competitor-witness["reference_observed_px"]))
        identity_ok = bool(wxyz[2]>0 and error<=.25*gap)
        partner_uv=project(T_ba[:3,:3]@wxyz+T_ba[:3,3],K)
        partner_gap=float(np.linalg.norm(np.subtract(witness["partner_observed_px"],witness["partner_neighbour_tip_px"])))
        partner_error=float(np.linalg.norm(partner_uv-witness["partner_observed_px"]))
        identity_ok = identity_ok and partner_error<=.25*partner_gap
        row["identity_validation"] = dict(feature=witness["feature"],xyz=wxyz.tolist(),
            reference_observed_px=witness["reference_observed_px"],reference_projected_px=predicted.tolist(),
            neighbour_tip_px=competitor.tolist(),tip_separation_px=gap,
            reference_error_px=error,partner_projected_px=partner_uv.tolist(),
            partner_error_px=partner_error,partner_tip_separation_px=partner_gap,ok=identity_ok)
    available = [v for v in checks if v["ok"] is not None]
    valid_geometry=(identity_ok and min(xa[2],xb[2])>0 and angle>=1 and
                    len(available)>=2 and all(v["ok"] for v in available))
    strict=valid_geometry and max(construction_errors)<=1.5
    # Keep a separate coarse estimate for a hidden landmark. Require a distinct
    # fruit-identity witness, three extra close-up views and a second stereo pair.
    coarse=False
    if valid_geometry and hidden and not strict and len(available)>=3 and max(construction_errors)<=3.:
        first,last=available[0]["frame"],available[-1]["frame"]
        alt=triangulate(K@np.asarray(all_poses[first]["T_camera_rack"])[:3],
                        K@np.asarray(all_poses[last]["T_camera_rack"])[:3],
                        measurements[first],measurements[last])
        split=float(np.linalg.norm(alt-xyz))
        row["independent_pair_check"]=dict(frames=[first,last],xyz=alt.tolist(),
                                         discrepancy_baseline_units=split)
        coarse=bool("identity_validation" in row and split < .05*xyz[2])
    if not strict and not coarse:
        row.update(status=fallback_status,reason="insufficient independent 3D confirmation")
        return row
    status="estimated_hidden" if coarse else ("triangulated_hidden" if hidden else "triangulated")
    row.update(status=status,position_xyz=xyz.tolist(),
               max_holdout_error_px=max(v["error_px"] for v in available))
    if hidden:
        row["reference_projection_px"]=project(xyz,K).tolist()
        return row
    direction=np.array(uv_a)-annotation["shoulder_px"]
    length_px=float(np.linalg.norm(direction))
    row["separation_from_calyx_px"]=length_px
    if length_px>=4 and not annotation.get("partial"):
        # Tool convention for simulation: X crosses the visible connection; +Y follows
        # its projected chord; +Z approaches from the reference camera. It is not a 3D stem tangent.
        d=dict(center_px=project(xyz,K),axis_to_calyx_px=(direction/length_px).tolist())
        pose=make_grasp_pose(d,K,xyz[2],units="rack_camera_baseline")
        row["T_rack_tool_candidate"]=pose["T_camera_tool"]
        row["quaternion_tool_to_rack_xyzw"]=quaternion_xyzw(pose["rotation_camera_tool"])
    return row


def stem_stage(destination, rack, fruits):
    try:
        path=os.path.relpath(rack/"scene.usda",destination).replace("\\","/")
    except ValueError:
        path=(rack/"scene.usda").resolve().as_posix()
    lines=['#usda 1.0','(', '    defaultPrim = "Orchard"', '    upAxis = "Y"',
           f'    subLayers = [@{path}@]',')','over "Orchard"','{','    def Scope "StemLandmarks"','    {']
    for f in fruits:
        if f["position_xyz"] is None:
            continue
        x,y,z=f["position_xyz"]
        color="(1,0.50,0.16)" if f["status"]=="estimated_hidden" else "(1,0.78,0.18)"
        lines.extend([f'        def Sphere "{f["id"]}"','        {',
                      '            double radius = 0.055',
                      f'            custom string localizationStatus = "{f["status"]}"',
                      f'            double3 xformOp:translate = ({x:.9g}, {-y:.9g}, {-z:.9g})',
                      '            uniform token[] xformOpOrder = ["xformOp:translate"]',
                      f'            color3f[] primvars:displayColor = [{color}]','        }'])
    (destination/"rack-stems.usda").write_text("\n".join([*lines,'    }','}','']),encoding="utf-8")


def infer_stems(video, results_dir, output):
    ann=json.loads((Path(__file__).parent/"data"/"rack90_stems.json").read_text(encoding="utf-8"))
    sha=hashlib.sha256()
    with Path(video).open("rb") as stream:
        for block in iter(lambda:stream.read(2**20),b""):
            sha.update(block)
    if sha.hexdigest()!=ann["video_sha256"]:
        raise ValueError("These reviewed observations apply to the original agriculture.mp4 only")
    results=Path(results_dir)
    report=json.loads((results/"result.json").read_text(encoding="utf-8"))
    overview=report["overview"]
    a,b=ann["reference_frame"],ann["partner_frame"]
    if (a,b)!=(overview["reference_frame"],overview["partner_frame"]):
        raise ValueError("Expected the frame-90/103 rack reconstruction")
    folder=results/overview["directory"]
    meta=json.loads((folder/"cameras.json").read_text(encoding="utf-8"))
    size=tuple(meta["image_size_wh"])
    if size!=tuple(ann["image_size_wh"]) or not np.allclose(meta["T_reference_camera"]["CameraA"],np.eye(4)):
        raise ValueError("Incompatible rack reference or image geometry")
    K=np.array(meta["K"])
    T_ba=np.linalg.inv(meta["T_reference_camera"]["CameraB"])
    points,_=read_cloud(folder/"scene.ply")
    distant=sorted({int(i) for f in ann["fruits"] if f.get("build_frames") for i in f["observations"]})
    tests=sorted({int(i) for f in ann["fruits"] for i in f["observations"]}-{a,b}-set(distant))
    camera_poses=localize_views(video,a,K,size,points,ann["fruits"],tests)
    if distant:
        from .stem_relocalization import localize_close_views
        camera_poses.update(localize_close_views(video,a,b,K,size,T_ba,distant))
    fruits=[locate_one(f,a,b,K,T_ba,camera_poses) for f in ann["fruits"]]
    h,w=size[1],size[0]
    viable=[f for f in fruits if f.get("T_rack_tool_candidate") and
            min(f["stem_px"][0],f["stem_px"][1],w-1-f["stem_px"][0],h-1-f["stem_px"][1])>=10]
    priority=max(viable,key=lambda f:f["separation_from_calyx_px"],default=None)
    out=dict(reference_frame=a,partner_frame=b,video=Path(video).name,video_sha256=sha.hexdigest(),
             image_size_wh=size,K=K,annotation_provenance=ann["provenance"],
             coords="camera of frame 90, +X right +Y down +Z forward, one unit = center distance between frame 90 and 103 cameras",
             units_to_metres=None,assumed_long_axis_fov_deg=report["assumed_long_axis_fov_deg"],
             observation_target="visible stem-like connection, may be a tie or winding; botanical identity unverified",
             acceptance=dict(min_parallax_deg=1.,max_build_error_px=1.5,min_extra_views=2,max_extra_error_px=3.,
                             hidden_coarse_estimate=dict(max_build_error_px=3.,min_extra_views=3,
                                max_split_pair_discrepancy_over_reference_depth=.05,
                                require_separate_fruit_tip_witness_in_both_wide_views=True)),
             camera_validation={str(i):c for i,c in camera_poses.items()},fruits=fruits,
             view_priority_if_inspecting=priority["id"] if priority else None,
             priority_rule="longest 2D separation from fruit cap among verified, non-partial landmarks at least 10 pixels from frame boundary; not a clearance test",
             tool_pose_convention="+Z camera-to-landmark; +Y is the image-plane direction from calyx to landmark projected orthogonal to +Z; +X crosses this direction",
             robot_cutting_validated=False)
    dest=Path(output)
    dest.mkdir(parents=True,exist_ok=True)
    render_stem_figure(video,out,dest/"rack-stems.jpg")
    stem_stage(dest,folder,fruits)
    with (dest/"rack-stems.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        table=csv.writer(stream)
        table.writerow(["fruit_id","localization","reference_u_px","reference_v_px","reference_pixel_type",
                        "X_baselines","Y_baselines","Z_baselines","max_heldout_error_px"])
        for f in fruits:
            uv=f["stem_px"] or f.get("reference_projection_px")
            kind="observed" if f["stem_px"] else ("projected" if uv else "")
            table.writerow([f["id"],f["status"],*(uv or ["",""]),kind,
                            *(f["position_xyz"] or ["","",""]),f.get("max_holdout_error_px","")])
    write_json(dest/"rack-stems.json",out)
    return out
