"""Associate trained Gaussian centres with independently measured picking intervals."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .rack_pose import project


def load_splats(path):
    types={"float":"<f4","float32":"<f4","double":"<f8","uchar":"u1","uint8":"u1"}
    with path.open("rb") as f:
        props=[]
        in_vertices=False
        n=None
        for raw in f:
            fields=raw.decode("ascii").strip().split()
            if fields[:1]==["format"] and fields[1]!="binary_little_endian":
                raise ValueError("Expected standard binary little-endian splats")
            if fields[:1]==["element"]:
                in_vertices=fields[1]=="vertex"
                if in_vertices:n=int(fields[2])
            if fields[:1]==["property"] and in_vertices:
                props.append((fields[2],types[fields[1]]))
            if fields==["end_header"]:break
        if not n:raise ValueError("No splats in PLY")
        result=np.fromfile(f,dtype=props,count=n)
        if len(result)!=n:raise ValueError("Incomplete splat PLY")
        return result


def distances(uv, trace):
    edges=np.diff(trace,axis=0)
    offsets=uv[:,None,:]-trace[None,:-1,:]
    along=np.clip(np.sum(offsets*edges,axis=2)/np.maximum(1.e-10,(edges*edges).sum(axis=1)),0,1)
    return np.linalg.norm(offsets-along[:,:,None]*edges,axis=2).min(axis=1)


def associate(root, model=None):
    out=root/"rack_gaussian"
    if model is None:
        model=out/"scene-splats.ply"
    s=load_splats(model)
    xyz=np.column_stack([s[k] for k in "xyz"])
    alpha=1/(1+np.exp(-np.clip(s["opacity"],-30,30)))
    scales=np.exp(np.clip(np.stack([s["scale_"+str(i)] for i in range(3)],axis=1),-16,8))
    directory=root/"rack_stems"
    report=json.loads((directory/"rack-stem-segments.json").read_text(encoding="utf-8"))
    anchors=json.loads((directory/"rack-stems.json").read_text(encoding="utf-8"))
    camera=json.loads((root/"rack_overview/cameras.json").read_text(encoding="utf-8"))
    k=np.asarray(report["K"])
    poses={int(i):np.asarray(v["T_camera_rack"]) for i,v in
        (anchors["camera_validation"]|report["extra_camera_validation"]).items() if v.get("ok")}
    poses[90]=np.eye(4)
    poses[103]=np.linalg.inv(camera["T_reference_camera"]["CameraB"])
    targets=[]
    for f in report["fruits"]:
        if f["candidate_interval_xyz"] is None:continue
        a,b=np.asarray(f["candidate_interval_xyz"])
        axis=b-a
        t=(xyz-a)@axis/np.dot(axis,axis)
        offset=np.linalg.norm((xyz-a)-t[:,None]*axis,axis=1)
        ids=np.flatnonzero((t>=0)&(t<=1)&(offset<=.09)&(alpha>=.1)&(np.median(scales,axis=1)<=.10))
        for index in f["checks"]["build_frames"]+f["checks"]["test_frames"]:
            if not len(ids):break
            T=poses[index]
            p=xyz[ids]@T[:3,:3].T+T[:3,3]
            uv=project(p,k)
            trace=np.asarray(f["observations"][str(index)])
            ids=ids[(p[:,2]>0)&(distances(uv,trace)<=1.3)]
        targets.append(dict(id=f["id"],candidate_interval_xyz=f["candidate_interval_xyz"],
            T_rack_tool_candidate=f["candidate_midpoint_T_rack_tool"],midpoint_xyz=f["candidate_midpoint_xyz"],
            views=f["checks"]["build_frames"]+f["checks"]["test_frames"],
            original_ply_indices=f["support_vertex_indices"],model_gaussian_indices=ids.tolist(),
            associated_centres_xyz=xyz[ids].tolist()))
    fusion=dict(model_file=model.name,model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
        segments_file="../rack_stems/rack-stem-segments.json",segments_sha256=hashlib.sha256((directory/"rack-stem-segments.json").read_bytes()).hexdigest(),
        original_cloud="../rack_overview/scene.ply",original_cloud_sha256=report["source_cloud_sha256"],
        T_model_rack=np.eye(4).tolist(),coordinate_frame=report["coordinate_frame"],units_to_metres=None,
        default_frame=116,preferred_target=report["recommended_id"],all_localized_anchors=[
            dict(id=f["id"],xyz=f["position_xyz"]) for f in anchors["fruits"]],
        association_rule={"interval_fraction":[0,1],"max_orthogonal_distance_baselines":.09,"min_opacity":.1,
            "max_median_axis_scale_baselines":.10,"max_trace_distance_each_view_at_540x960_px":1.3},
        interpretation="Gaussian centres are learned appearance primitives compatible with the independently measured interval. Counts depend on training, thresholds and resolution. They do not measure physical stem thickness or establish material identity.",
        targets=targets)
    path=out/"scene-fusion.json"
    temp=path.with_suffix(".partial")
    temp.write_text(json.dumps(fusion,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    temp.replace(path)
    print("Geometry-compatible trained primitives:",{f["id"]:len(f["model_gaussian_indices"]) for f in targets})
    return fusion


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=Path("results"))
    args=parser.parse_args()
    associate(args.results)
