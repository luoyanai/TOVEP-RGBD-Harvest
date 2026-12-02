"""Recover visible, straight connection spans from finite line traces in real views."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from .io import open_video, read_rgb
from .pipeline import write_json
from .rack_pose import project, read_cloud
from .stems import triangulate, localize_views


# Offsets in display pixels from each fruit's independently identified knot.
# The guide brackets the unwrapped side of the visible connection. It is used
# only to find the thin ridge in each RGB image, never as a depth measurement.
# Each list runs from nearer the calyx to farther along the exposed connection.
GUIDES = {
    "S01": ([-.8,-9.0], [-2.,-16.], [-6.8,-26.]),
    "S02": ([-5.2,-9.0], [-8.5,-16.6], [-11.6,-25.], [-14.5,-31.]),
    "S04": ([-.2,-40.0], [-2.3,-46.4], [-4.7,-53.3]),
    "S06": ([1.7,-3.2], [4.8,-7.2], [8.,-11.3], [10.2,-16.]),
    "S07": ([2.7,-4.7], [5.0,-10.], [6.9,-17.], [7.5,-23.]),
    "S09": ([2.1,-2.3], [4.2,-6.4], [6.0,-12.1], [8.1,-19.5]),
    "S10": ([.5,-3.5], [.8,-9.0], [.0,-16.5], [-.5,-20.]),
}

# A shortened or hidden connector can be measured as a landmark without
# containing a distinct, sufficiently exposed span. These cases were reviewed
# at native resolution across 60–150 and the available close-up views.
UNAVAILABLE = {
    "S03": "The visible winding emerges into overlapping leaf and vine edges.",
    "S05": "A crossing leaf hides the narrow lead immediately above the winding.",
    "S08": "The higher lead is obscured by a leaf in the rack construction views; the visible hook is a winding.",
}
CHECK_WIDTH = 1.25

# Absolute image traces for strands with strong perspective or cropping
# differences. Their finite extents were read separately on native frames.
VIEW_GUIDES = {
    "S04": {
        90: [[444.1,373.8],[442.5,368.5],[440.65,362.0]],
        103: [[424.9,381.6],[423.1,376.2],[421.3,370.0]],
        79: [[443.4,375.0],[441.9,369.8],[439.2,362.7]],
        114: [[413.0,381.0],[411.8,376.1],[409.8,370.9]],
    },
    "S06": {
        103: [[524.5,568.3],[524.5,562.0],[524.1,555.3]],
        114: [[515.8,577.5],[516.0,570.3],[515.6,563.0]],
        108: [[521.3,571.2],[521.6,565.1],[521.1,557.0]],
        120: [[507.2,587.6],[507.1,580.7],[507.4,573.6]],
    },
    "S07": {
        103: [[530.2,578.5],[531.2,568.0],[531.6,558.0],[530.8,552.8]],
        114: [[520.4,588.7],[521.8,576.0],[522.8,568.0],[523.1,562.0]],
        108: [[527.2,582.5],[528.2,571.5],[528.8,562.0],[528.4,556.9]],
        120: [[511.4,599.8],[512.8,587.5],[514.2,576.5],[514.4,573.0]],
    },
}


def sample(image, pixels):
    """Bilinear RGB in map display coordinates, from the full-resolution video."""
    uv = (np.asarray(pixels, np.float32)+.5)*2-.5
    shape = uv.shape[:-1]
    val = cv2.remap(image, uv.reshape(-1,1,2), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return val.reshape(*shape,3).astype(float)


def trace_rgb(image, guide):
    """Snap each guide sample to a locally two-sided color ridge."""
    lengths=np.r_[0,np.cumsum(np.linalg.norm(np.diff(guide,axis=0),axis=1))]
    at=np.linspace(0,lengths[-1],max(6,int(lengths[-1]*2)+1))
    center=np.column_stack([np.interp(at,lengths,guide[:,k]) for k in (0,1)])
    tangents=np.gradient(center,axis=0)
    normals=np.column_stack([-tangents[:,1],tangents[:,0]])
    normals/=np.linalg.norm(normals,axis=1)[:,None]
    offsets=np.arange(-2.5,2.51,.25)
    tested=center[:,None]+offsets[None,:,None]*normals[:,None]
    mid=sample(image,tested)
    scores=[]
    for r in (1.,1.5,2.):
        v1 = mid - sample(image,tested-r*normals[:,None])
        v2 = mid - sample(image,tested+r*normals[:,None])
        scores.append(np.sqrt(np.maximum(0,np.sum(v1*v2,axis=-1))))
    strength=np.max(scores,axis=0)
    # Favor a continuous ridge, with a mild tether to the independently drawn
    # region and a strong penalty for switching sides at a crossing.
    local=np.minimum(strength,95) - 3*np.abs(offsets)[None]
    DP=local[0].copy()
    transition=12*np.abs(offsets[:,None]-offsets[None])
    parents=[]
    for line in local[1:]:
        matrix=DP[:,None]-transition
        frm=np.argmax(matrix,axis=0)
        DP=line+matrix[frm,np.arange(len(offsets))]
        parents.append(frm)
    path=[int(np.argmax(DP))]
    for frm in reversed(parents):
        path.append(int(frm[path[-1]]))
    index=np.asarray(path[::-1])
    corr=offsets[index]
    corr=np.convolve(np.pad(corr,(2,2),mode="edge"),[.1,.2,.4,.2,.1],mode="valid")
    return center+corr[:,None]*normals, strength[np.arange(len(index)),index]


def line_distance(uv, path):
    d=np.diff(path,axis=0)
    delta=np.asarray(uv)[...,None,:]-path[:-1]
    t=np.clip(np.sum(delta*d,axis=-1)/np.maximum(1e-9,np.sum(d*d,axis=1)),0,1)
    residual=delta-t[...,None]*d
    dist=np.linalg.norm(residual,axis=-1)
    idx=np.argmin(dist,axis=-1)
    return np.take_along_axis(dist,np.asarray(idx)[...,None],axis=-1)[...,0],idx


def epiline_cross(F, uv, path):
    line=F @ np.r_[uv,1.]
    norm=np.linalg.norm(line[:2])
    if norm<1e-9:
        return None
    line/=norm
    d=path@line[:2]+line[2]
    idx=np.flatnonzero((d[:-1]*d[1:]<=0) & (np.abs(np.diff(d))>1e-6))
    if len(idx)!=1:
        return None
    j=idx[0]
    edge=path[j+1]-path[j]
    sine=abs(np.dot(edge,line[:2]))/max(np.linalg.norm(edge),1e-9)
    if sine < .35:
        return None
    return path[j]+edge*d[j]/(d[j]-d[j+1]), float(sine)


def epipolar_matrix(K, T1, T2):
    relative=T2 @ np.linalg.inv(T1)
    x,y,z=relative[:3,3]
    cross=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    inv=np.linalg.inv(K)
    return inv.T @ cross @ relative[:3,:3] @ inv


def endpoint_sensitivity(P, Q, F, u, line):
    """Linearized xyz sigma for isotropic 1 px in A and 1 px normal error in B."""
    matched=epiline_cross(F,u,line)
    if matched is None:
        return None
    v=matched[0]
    _,j=line_distance(v,line)
    tangent=line[j+1]-line[j]
    tangent=tangent/np.linalg.norm(tangent)
    normal=np.array([-tangent[1],tangent[0]])
    def shifted(du,dv):
        ep=F@np.r_[u+du,1.]
        origin=v+dv*normal
        offset=-(ep[:2]@origin+ep[2])/(ep[:2]@tangent)
        return triangulate(P,Q,u+du,origin+offset*tangent)
    derivatives=[]
    for step in .1*np.eye(3):
        derivatives.append((shifted(step[:2],step[2])-shifted(-step[:2],-step[2]))/.2)
    return np.linalg.norm(derivatives,axis=0).tolist()


def to_image(xyz,T,K):
    return project(np.asarray(xyz) @ T[:3,:3].T + T[:3,3], K)


def longest_run(mask):
    padded=np.r_[False,mask,False].astype(int)
    starts=np.flatnonzero(np.diff(padded)==1)
    ends=np.flatnonzero(np.diff(padded)==-1)
    if not len(starts):
        return np.array([],int)
    best=np.argmax(ends-starts)
    return np.arange(starts[best],ends[best])


def raw_support(row, cloud, colors, segment, raw, traces, cameras, K, views):
    """Original vertices whose projected pixels and colors agree with the traced wire."""
    direction=segment[1]-segment[0]
    fractions=(cloud-segment[0]) @ direction / np.dot(direction,direction)
    close=(fractions>=0)&(fractions<=1)
    xyz_on_line=segment[0]+fractions[:,None]*direction
    # Narrow absolute depth difference. An uncertainty envelope is not used to
    # label vertices as stem: a broad envelope can swallow a background leaf.
    close &= np.abs(cloud[:,2]-xyz_on_line[:,2]) < min(.16,.009*segment[:,2].mean())
    idx=np.flatnonzero(close)
    if not len(idx):
        return []
    a,b=views[:2]
    # Full-rack PLY colors were sampled from frame 90. Compare directly there.
    # For a hidden close-up reconstruction the map is not evidence of the wire.
    if a!=90 or b!=103:
        return []
    for i in views:
        uv=to_image(cloud[idx],cameras[i],K)
        if not len(uv):
            break
        dist,j=line_distance(uv,traces[i])
        lo=np.maximum(0,j-1);hi=np.minimum(len(traces[i])-1,j+2)
        tangent=traces[i][hi]-traces[i][lo]
        normals=np.column_stack([-tangent[:,1],tangent[:,0]])
        normals/=np.maximum(1e-7,np.linalg.norm(normals,axis=1)[:,None])
        axis=traces[i][j]
        mid=sample(raw[i],axis)
        left=sample(raw[i],axis-2*normals);right=sample(raw[i],axis+2*normals)
        # Both flanks should differ from the wire itself. A leaf boundary or an
        # ambiguous similarly coloured background is insufficient support.
        distance=np.linalg.norm(colors[idx]-mid,axis=1)
        contrast=np.sqrt(np.maximum(0,np.sum((mid-left)*(mid-right),axis=1)))
        keep=(dist<(.75 if i in (a,b) else 1.10)) & (contrast>11)
        if i==a:
            keep &= ((distance<36) & (distance+3<np.linalg.norm(colors[idx]-left,axis=1))
                     & (distance+3<np.linalg.norm(colors[idx]-right,axis=1)))
        idx=idx[keep]
    return idx.tolist()


def evaluate(fruit,raw,poses,K,cloud,colors):
    name=fruit["id"]
    row=dict(id=name,status="unresolved",segment_xyz=None,segment_reference_uv=None,
             candidate_interval_xyz=None,candidate_reference_uv=None,candidate_midpoint_xyz=None,
             candidate_midpoint_T_rack_tool=None,pose_orientation_source=None,support_vertex_indices=[],
             observations={},checks={},reason=UNAVAILABLE.get(name),harvestability_verified=False)
    if name not in GUIDES:
        return row
    seeds={int(i):np.array(v) for i,v in fruit["observations"].items()}
    a,b=(870,920) if name=="S01" else (90,103)
    if name in ("S06","S07"):
        a,b=103,114
        # Independent native-image tracking of the labelled knot onto these
        # views; the above-knot guide itself is remeasured on each RGB frame.
        initial=np.asarray(seeds[a],np.float32).reshape(1,1,2)*2+.5
        for i in (108,120):
            g,h=[cv2.cvtColor(raw[k],cv2.COLOR_RGB2GRAY) for k in (a,i)]
            opts=dict(winSize=(25,25),maxLevel=4)
            q,ok,_=cv2.calcOpticalFlowPyrLK(g,h,initial,None,**opts)
            reverse,ok2,_=cv2.calcOpticalFlowPyrLK(h,g,q,None,**opts)
            if ok.any() and ok2.any() and np.linalg.norm(reverse-initial)<1.0:
                seeds[i]=(q[0,0]-.5)/2
    test=[i for i in seeds if i not in (a,b) and i in poses]
    views=[a,b,*test]
    if name in VIEW_GUIDES:
        views=[i for i in views if i in VIEW_GUIDES[name]]
    traces,quality={},{}
    for i in views:
        guide=(np.asarray(VIEW_GUIDES[name][i]) if name in VIEW_GUIDES
               else seeds[i]+np.asarray(GUIDES[name]))
        if np.any(guide<2) or np.any(guide>[537,957]):
            if i in (a,b):
                row["reason"]="The smooth side of the winding is clipped in a construction image."
                return row
            continue
        traces[i],quality[i]=trace_rgb(raw[i],guide)
        row["observations"][str(i)] = np.round(traces[i],3).tolist()
    test=[i for i in test if i in traces]
    views=[a,b,*test]
    if len(test)<2:
        row["reason"]="Insufficient localized independent views."
        return row
    F=epipolar_matrix(K,poses[a],poses[b])
    Pa,Pb=K@poses[a][:3],K@poses[b][:3]
    xyz=np.full((len(traces[a]),3),np.nan)
    sines=np.zeros(len(xyz))
    accepted=np.zeros(len(xyz),bool)
    errs=np.full((len(xyz),len(test)),np.nan)
    for j,p in enumerate(traces[a]):
        matched=epiline_cross(F,p,traces[b])
        if matched is None:
            continue
        q,sines[j]=matched
        _,ib=line_distance(q,traces[b])
        if min(quality[a][j],quality[b][ib]) < 10.:
            continue
        x=triangulate(Pa,Pb,p,q)
        if not (x[2]>0 and all((T[:3,:3]@x+T[:3,3])[2]>0 for T in [poses[i] for i in views])):
            continue
        xyz[j]=x
        for k,i in enumerate(test):
            residual,near=line_distance(to_image(x,poses[i],K),traces[i])
            if quality[i][near]>=8.:
                errs[j,k]=residual
        accepted[j]=np.sum(errs[j]<=CHECK_WIDTH)>=2 and np.nanmax(errs[j],initial=0.)<=2.
    run=longest_run(accepted)
    row["checks"].update(build_frames=[a,b],test_frames=test,checked_reference_samples=len(xyz),
                         consecutive_passing_samples=len(run),reference_view=a)
    if len(run)<8:
        row["reason"]="No long enough continuous ridge survived color, stereo and independent-view tests."
        return row
    indices=run[[0,-1]]
    ref_span=np.linalg.norm(traces[a][indices[1]]-traces[a][indices[0]])
    if ref_span<5:
        row["reason"]="Trace evidence spans less than five display pixels."
        return row
    # Reconstruct each endpoint from its own cross-view line correspondence.
    # The 3D interval is the straight chord and is tested against the finite
    # image ridge throughout. Along-line position in held-out frames is not an
    # independent feature correspondence and cannot validate axial sliding.
    ends=xyz[indices]
    fine=ends[0]+np.linspace(0,1,19)[:,None]*(ends[1]-ends[0])
    by_view={str(i):float(np.max(line_distance(to_image(fine,poses[i],K),traces[i])[0])) for i in views}
    angles=[]
    for x in ends:
        ca,cb=(-poses[i][:3,:3].T @ poses[i][:3,3] for i in (a,b))
        v,w=x-ca,x-cb
        angles.append(float(np.rad2deg(np.arccos(np.clip(v@w/np.linalg.norm(v)/np.linalg.norm(w),-1,1)))))
    row["checks"].update(reference_length_px=float(ref_span),endpoint_parallax_deg=angles,
                         minimum_line_epipolar_crossing_sine=float(sines[run].min()),
                         max_chord_to_image_trace_px=by_view,
                         endpoint_xyz_sigma_if_1px_image_readout=[
                             endpoint_sensitivity(Pa,Pb,F,traces[a][j],traces[b]) for j in indices],
                         centerline_samples_xyz=np.round(xyz[run],6).tolist())
    if min(angles)<1 or any(v>2.0 for v in by_view.values()):
        row["reason"]="Insufficient parallax or the reconstructed chord leaves the observed ridge."
        return row
    row.update(status="visible_span_only", segment_xyz=ends.tolist(),
               segment_reference_uv=project(ends,K).tolist(),
               reason="Visible connection span, insufficient interior length for a candidate.")
    # Remove at least two pixels at each end of the multi-view supported span.
    margin=max(2.,.15*ref_span)
    if ref_span-2*margin<5:
        return row
    frac=margin/ref_span
    candidate=ends[0]+np.array([frac,1-frac])[:,None]*(ends[1]-ends[0])
    cp=to_image(candidate,poses[a],K)
    distance_to_winding=float(np.min(np.linalg.norm(cp-seeds[a],axis=1)))
    if distance_to_winding<4.:
        row["reason"]="The trimmed interval remains too close to the annotated winding."
        return row
    midpoint=candidate.mean(axis=0)
    row.update(status="visual_candidate",candidate_interval_xyz=candidate.tolist(),
               candidate_reference_uv=project(candidate,K).tolist(),candidate_midpoint_xyz=midpoint.tolist(),
               reason="Interior of a multiview-visible slender connector; material and tool clearance remain unverified.")
    row["checks"].update(trim_each_end_reference_px=float(margin),
                         candidate_length_reference_px=float(np.linalg.norm(cp[1]-cp[0])),
                         candidate_to_winding_px=distance_to_winding)
    if fruit["T_rack_tool_candidate"] is not None:
        T=np.array(fruit["T_rack_tool_candidate"])
        T[:3,3]=midpoint
        row.update(candidate_midpoint_T_rack_tool=T.tolist(),
                   pose_orientation_source="Rotation retained from the original view-based tool convention; translation at interval midpoint.")
    row["support_vertex_indices"]=raw_support(row,cloud,colors,candidate,raw,traces,poses,K,views)
    rack_uv=np.asarray(row["candidate_reference_uv"])
    visible=np.all((rack_uv >= [-.5,-.5]) & (rack_uv < [539.5,959.5]),axis=1)
    row["candidate_reference_visibility"]=("inside_display" if visible.all() else
                                          "partly_inside_display" if visible.any() else "outside_display")
    row["original_support_assessment"]=("observed_vertex_compatibility" if row["support_vertex_indices"]
                                        else "no_original_vertex_passed" if (a,b)==(90,103)
                                        else "no_reference_observation_of_interval")
    return row


def infer_segments(video,results_dir,output_path):
    root=Path(results_dir)
    stemfile=root/"rack_stems"/"rack-stems.json"
    report=json.loads(stemfile.read_text(encoding="utf-8"))
    if (report["reference_frame"],report["partner_frame"],report["image_size_wh"])!=(90,103,[540,960]):
        raise ValueError("Expected reviewed rack map 90/103 at 540x960 pixels")
    sha=hashlib.sha256()
    with Path(video).open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):
            sha.update(block)
    if sha.hexdigest()!=report["video_sha256"]:
        raise ValueError("The manually reviewed slender-connection regions require the original video")
    path=root/"rack_overview"/"scene.ply"
    points,colors=read_cloud(path)
    meta=json.loads((path.parent/"cameras.json").read_text(encoding="utf-8"))
    poses={int(i):np.array(v["T_camera_rack"]) for i,v in report["camera_validation"].items() if v["ok"]}
    poses.update({90:np.eye(4),103:np.linalg.inv(meta["T_reference_camera"]["CameraB"])})
    K=np.array(report["K"])
    extra=localize_views(video,90,K,(540,960),points,report["fruits"],[108])
    poses.update({i:np.array(v["T_camera_rack"]) for i,v in extra.items() if v["ok"]})
    cap=open_video(video)
    try:
        raw={i:read_rgb(cap,i,1920) for i in poses}
    finally:
        cap.release()
    if any(im is None or im.shape[:2]!=(1920,1080) for im in raw.values()):
        raise ValueError("Expected native video in display orientation 1080x1920")
    fruits=[evaluate(f,raw,poses,K,points,colors) for f in report["fruits"]]
    viable=[f for f in fruits if f["candidate_interval_xyz"] is not None]
    # Prefer direct rack views, corroborating original vertices and a longer
    # visibly free span; all remaining inspection priorities are display-only.
    ranked=sorted(viable,key=lambda f:(f["checks"]["reference_view"]==90,
                                       bool(f["support_vertex_indices"]),
                                       f["checks"]["candidate_length_reference_px"]),reverse=True)
    out=dict(schema_version=1,reference_frame=90,image_size_wh=[540,960],K=K,
             coordinate_frame=report["coords"],units_to_metres=None,video_sha256=report["video_sha256"],
             source_cloud="rack_overview/scene.ply",source_vertex_count=len(points),
             extra_camera_validation=extra,
             source_cloud_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
             recommended_id=ranked[0]["id"] if ranked else None,
             ranking_rule="Prefer direct overview reconstruction, then any original vertex corroboration, then projected interior length.",
             method="Native RGB ridge tracing guided by reviewed local appearance. Each 3D sample uses a reference pixel and an independently traced partner ridge intersected with its epipolar line. Other camera images test finite line reprojection.",
             candidate_definition="Trimmed visually exposed smooth connection span above the winding. Biological identity, tool clearance, metric length and harvestability require physical verification.",
             support_definition="Zero-based original source_cloud row indices filtered within the TRIMMED candidate_interval_xyz, not the longer visible segment. Require 3D along-span inclusion, absolute reference-depth difference below min(0.16, 0.009*Z) baselines, projected distance below 0.75 px in both build images and 1.10 px in every available check image, contrast against both sides and original color matching the reference ridge better than its flanks. Count no raw evidence where the interval is outside the rack reference. These checks do not establish material identity.",
             observations_definition="Per-frame, independently RGB-refined centerline traces in displayed 540x960 coordinates. The endpoint pairs are intersections with finite lines, not four manually matched point features. Checks in other frames bound normal displacement and finite extent, not axial optical flow.",
             sensitivity_definition="Endpoint XYZ standard deviation from independent 1 px isotropic A readout and 1 px B line-normal error, linearized with fixed cameras. Camera, optics, plant motion and material identity uncertainty are additional.",
             harvestability_verified=False,fruits=fruits)
    write_json(Path(output_path),out)
    return out


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--video",default="agriculture.mp4")
    cli.add_argument("--results",default="results")
    cli.add_argument("--output",default="results/rack_stems/rack-stem-segments.json")
    a=cli.parse_args()
    cv2.setNumThreads(2)
    infer_segments(a.video,a.results,a.output)
