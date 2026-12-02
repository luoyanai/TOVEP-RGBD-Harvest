"""Build calibrated, RGB stereo seeds for the rack Gaussian reconstruction."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .io import open_video, read_rgb
from .rack_pose import read_cloud, project


def match(reference, partner, K, left_pose, right_pose, anchors):
    h,w=reference.shape[:2]
    relative=right_pose@np.linalg.inv(left_pose)
    rl,rr,pl,pr,q,_,_=cv2.stereoRectify(K,None,K,None,(w,h),relative[:3,:3],relative[:3,3],
        flags=cv2.CALIB_ZERO_DISPARITY,alpha=.55)
    vertical=abs(pr[1,3])>abs(pr[0,3])
    axis=int(vertical)
    left_xyz=anchors@left_pose[:3,:3].T+left_pose[:3,3]
    right_xyz=anchors@right_pose[:3,:3].T+right_pose[:3,3]
    maps,grays,valid,uvs=[],[],[],[]
    for rgb,rot,P,xyz in [(reference,rl,pl,left_xyz),(partner,rr,pr,right_xyz)]:
        mx,my=cv2.initUndistortRectifyMap(K,None,rot,P,(w,h),cv2.CV_32FC1)
        gray=cv2.remap(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),mx,my,cv2.INTER_LINEAR)
        mask=(mx>1)&(mx<w-2)&(my>1)&(my<h-2)
        maps.append((mx,my))
        grays.append(np.ascontiguousarray(gray.T if vertical else gray))
        valid.append(mask.T if vertical else mask)
        uvs.append(project(xyz@rot.T,P[:3,:3]))
    l,r=uvs
    good=(left_xyz[:,2]>0)&(right_xyz[:,2]>0)
    for u in uvs:
        good&=(u[:,0]>2)&(u[:,0]<w-3)&(u[:,1]>2)&(u[:,1]<h-3)
    if good.sum()<300:
        return None
    disparity=(l[:,axis]-r[:,axis])[good]
    low,high=np.percentile(disparity,[.2,99.8])
    start=int(np.floor(low))-8
    count=int(np.ceil((high+8-start)/16))*16
    if count<16 or count>min(384,grays[0].shape[1]/2):
        return None
    def compute(a,b,min_disp):
        matcher=cv2.StereoSGBM_create(minDisparity=min_disp,numDisparities=count,blockSize=5,
            P1=8*25,P2=32*25,disp12MaxDiff=1,preFilterCap=31,uniquenessRatio=10,
            speckleWindowSize=75,speckleRange=2,mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
        return matcher.compute(a,b).astype("f4")/16
    dl=compute(*grays,start)
    reverse_start=1-start-count
    dr=compute(grays[1],grays[0],reverse_start)
    y,x=np.indices(dl.shape)
    dest=np.rint(x-dl).astype(int)
    inside=(dest>=0)&(dest<dl.shape[1])
    dest=np.clip(dest,0,dl.shape[1]-1)
    agree=np.abs(dl+dr[y,dest])<=.75
    intensity=np.abs(grays[0].astype(float)-grays[1][y,dest])
    contrast=cv2.blur(cv2.absdiff(grays[0],cv2.GaussianBlur(grays[0],(7,7),1.5)).astype("f4"),(7,7))
    keep=inside&valid[0]&valid[1][y,dest]&(dl>=start)&(dr[y,dest]>=reverse_start)&agree&(contrast>1.4)&(intensity<24)
    if vertical:
        dl=np.ascontiguousarray(dl.T);keep=keep.T
    rec=cv2.reprojectImageTo3D(dl,q)@rl
    z=rec[:,:,2]
    min_z,max_z=np.percentile(left_xyz[good,2],[.1,99.9])
    keep&=(z>min_z*.6)&(z<max_z*2)&np.isfinite(rec).all(axis=2)
    x,y=np.rint(l[good]).astype(int).T
    supported=keep[y,x]
    if supported.sum()<80:
        return None
    depth_residual=float(np.median(np.abs(z[y[supported],x[supported]]/left_xyz[good,2][supported]-1)))
    if depth_residual>.09:
        return None
    y,x=np.nonzero(keep)
    xyz=(rec[y,x]-left_pose[:3,3])@left_pose[:3,:3]
    mx,my=maps[0]
    rgb=reference[np.rint(my[y,x]).astype(int),np.rint(mx[y,x]).astype(int)]
    return xyz.astype("f4"),rgb,dict(consistent_samples=len(x),anchor_matches=int(supported.sum()),
        median_relative_depth_difference=depth_residual)


def write_ply(path,xyz,rgb):
    dtype=[(p,"<f4") for p in "xyz"]+[(p,"u1") for p in ("red","green","blue")]
    out=np.empty(len(xyz),dtype=dtype)
    for j,k in enumerate("xyz"):
        out[k]=xyz[:,j]
    for j,k in enumerate(("red","green","blue")):
        out[k]=rgb[:,j]
    header="ply\nformat binary_little_endian 1.0\ncomment rack frame 90 optical coordinates\nelement vertex "+str(len(xyz))+"\n"
    pending=path.with_suffix(".pending")
    with pending.open("wb") as f:
        f.write((header+"".join("property float "+k+"\n" for k in "xyz")+"".join("property uchar "+k+"\n" for k in ["red","green","blue"])+"end_header\n").encode())
        out.tofile(f)
    pending.replace(path)


def build(video,rack,output,dataset,limit):
    cv2.setNumThreads(4)
    output.mkdir(exist_ok=True,parents=True)
    cam=json.loads((rack/"cameras.json").read_text())
    K=np.asarray(cam["K"]).copy()
    model_wh=np.array(cam["image_size_wh"])
    points,colors=read_cloud(rack/"scene.ply")
    poses={90:np.eye(4),103:np.linalg.inv(cam["T_reference_camera"]["CameraB"])}
    pairs=[(90,103),(103,90)]
    if dataset:
        meta=json.loads(dataset.read_text(encoding="utf-8"))
        train={r["frame"]:np.array(r["T_camera_rack"]) for r in meta["frames"] if r["split"]=="train"}
        if not set(poses).issubset(train):
            raise ValueError("The source map images must belong to training")
        poses.update(train)
        candidates=sorted(train)
        centers={i:np.linalg.inv(poses[i])[:3,3] for i in candidates}
        for i in np.linspace(0,len(candidates)-1,min(9,len(candidates))).round().astype(int):
            a=candidates[i]
            choices=[b for b in candidates if b!=a and 0.55<np.linalg.norm(centers[a]-centers[b])<2.3 and abs(b-a)<48]
            if choices:
                pairs.append((a,min(choices,key=lambda b:abs(np.linalg.norm(centers[a]-centers[b])-1.25))))
    cap=open_video(video)
    try:
        frames={i:read_rgb(cap,i,1280) for i in sorted({v for pair in pairs for v in pair})}
    finally:
        cap.release()
    scale=np.asarray(frames[90].shape[1::-1])/model_wh
    K[:2]*=scale[:,None];K[:2,2]+=(scale-1)/2
    rng=np.random.default_rng(90)
    coords=[];rgbs=[];metrics=[]
    for a,b in dict.fromkeys(pairs):
        pair=match(frames[a],frames[b],K,poses[a],poses[b],points)
        if pair is None:
            continue
        xyz,rgb,diagnostic=pair
        metrics.append(dict(frames=[a,b],**diagnostic))
        take=rng.choice(len(xyz),min(150000,len(xyz)),replace=False)
        coords.append(xyz[take]);rgbs.append(rgb[take])
    if coords:
        add=np.concatenate(coords);added_rgb=np.concatenate(rgbs)
        # World-space voxel occupancy avoids oversampling repeated views while
        # retaining the original map vertices as fixed initialization references.
        cells=np.floor(np.vstack([points,add])/.018).astype("i4")
        order=np.unique(np.ascontiguousarray(cells).view("V12").ravel(),return_index=True)[1]
        pool=order[order>=len(points)]-len(points)
        take=rng.choice(pool,min(max(0,limit-len(points)),len(pool)),replace=False)
        xyz=np.vstack([points,add[take]]);rgb=np.vstack([colors,added_rgb[take]])
    else:
        xyz,rgb=points,colors
    write_ply(output/"seed.ply",xyz,rgb)
    report=dict(source_cloud_points=len(points),seed_points=len(xyz),stereo_seed_count=len(xyz)-len(points),
        frame="camera 90 optical",stereo_image_size_wh=frames[90].shape[1::-1],pairs=metrics,voxel_spacing_baselines=.018)
    (output/"seed-summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video",type=Path,default=Path("agriculture.mp4"))
    p.add_argument("--rack",type=Path,default=Path("results/rack_overview"))
    p.add_argument("--output",type=Path,default=Path("results/rack_gaussian"))
    p.add_argument("--dataset",type=Path)
    p.add_argument("--limit",type=int,default=135000)
    a=p.parse_args()
    build(a.video,a.rack,a.output,a.dataset,a.limit)
