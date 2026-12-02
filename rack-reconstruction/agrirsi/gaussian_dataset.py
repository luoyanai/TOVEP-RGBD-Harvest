"""Build a native RGB dataset registered to the fixed rack PLY for view synthesis."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .io import open_video, read_rgb
from .rack_pose import front_vertices, project, read_cloud, validation_landmarks
from .scene import reconstruct_pair


def track(previous, current, uv):
    if len(uv)<8:
        return uv[:0], np.zeros(len(uv), bool)
    p=np.ascontiguousarray(uv,dtype=np.float32).reshape(-1,1,2)
    opts=dict(winSize=(25,25),maxLevel=4,
              criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,25,.01))
    q,s1,_=cv2.calcOpticalFlowPyrLK(previous,current,p,None,**opts)
    back,s2,_=cv2.calcOpticalFlowPyrLK(current,previous,q,None,**opts)
    q=q[:,0]
    h,w=current.shape
    good=((s1[:,0]>0)&(s2[:,0]>0)&(np.linalg.norm(back[:,0]-p[:,0],axis=1)<.85)
          &(q[:,0]>2)&(q[:,0]<w-3)&(q[:,1]>2)&(q[:,1]<h-3))
    return q[good],good


def fit_camera(frame,ids,xy,xyz,testing,K,anchor=None):
    test=testing[ids]
    fit_xyz,fit_uv=xyz[ids[~test]],xy[~test]
    audit=dict(tracks=len(ids),validation_tracks=int(test.sum()))
    if len(fit_xyz)<30 or test.sum()<10:
        return None,dict(**audit,reason="insufficient historical map tracks")
    if anchor is None:
        cv2.setRNGSeed(1337+frame)
        ok,r,t,s=cv2.solvePnPRansac(fit_xyz,fit_uv,K,None,iterationsCount=600,
            reprojectionError=2.0,confidence=.9995,flags=cv2.SOLVEPNP_EPNP)
        if not ok or s is None or len(s)<30:
            return None,dict(**audit,reason="insufficient PnP consensus")
        r,t=cv2.solvePnPRefineLM(fit_xyz[s[:,0]],fit_uv[s[:,0]],K,None,r,t)
        anchor=np.eye(4)
        anchor[:3,:3]=cv2.Rodrigues(r)[0]
        anchor[:3,3]=t.ravel()
    camera_pts=xyz[ids] @ anchor[:3,:3].T + anchor[:3,3]
    err=np.linalg.norm(project(camera_pts,K)-xy,axis=1)
    inliers=(err<=2.) & (camera_pts[:,2]>0)
    cells=np.unique(np.floor(xy[~test & inliers] / [90,160]),axis=0)
    audit.update(fit_inliers=int(np.sum(~test & inliers)),fit_inlier_fraction=float(inliers[~test].mean()),
                 validation_median_px=float(np.median(err[test])),validation_p90_px=float(np.percentile(err[test],90)),
                 validation_fraction_within_2px=float(np.mean(inliers[test])),occupied_grid_cells=len(cells))
    success=(audit["fit_inliers"]>=50 and len(cells)>=7 and audit["validation_tracks"]>=20
             and audit["validation_median_px"]<1.55 and audit["validation_fraction_within_2px"]>=.60)
    if not success:
        return None,dict(**audit,reason="insufficient coverage or independent projection agreement")
    audit["fit_median_px"]=float(np.median(err[~test & inliers]))
    return anchor,audit


def make_dataset(video,results,output,start=0,stop=240,step=4):
    results,output=Path(results),Path(output)
    overview=results/"rack_overview"
    calibration=json.loads((overview/"cameras.json").read_text(encoding="utf-8"))
    K=np.array(calibration["K"],dtype=float)
    if calibration['image_size_wh']!=[540,960] or not np.allclose(calibration["T_reference_camera"]["CameraA"],np.eye(4)):
        raise ValueError("Expected the original frame-90 rack PLY")
    metadata=json.loads((results/"result.json").read_text(encoding="utf-8"))
    a,b=metadata['overview']['reference_frame'],metadata['overview']['partner_frame']
    if (a,b)!=(90,103) or not (start < a < b < stop):
        raise ValueError("This dataset requires the original 90/103 rack reconstruction")
    if step<2:
        raise ValueError('Use a train step of at least 2 so the split has separate views')
    train=sorted(set([a,b,*range(start,stop,step)]))
    # A held-out image never relays an LK track into any training observation.
    held=sorted(set(range(start+step//2,stop,4*step))-set(train))
    cap=open_video(video)
    try:
        fps=cap.get(cv2.CAP_PROP_FPS)
        if stop>cap.get(cv2.CAP_PROP_FRAME_COUNT):
            raise ValueError("Frame range exceeds video")
        images={idx:read_rgb(cap,idx,960) for idx in sorted(set(train+held))}
        if any(im is None for im in images.values()):
            raise ValueError('Frame extraction failed')
        grays={idx:cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for idx,im in images.items()}
        points,_=read_cloud(overview/"scene.ply")
        fixed=validation_landmarks(points,front_vertices(points,K,(540,960)),images[a],K)
        cv2.setRNGSeed(42)
        scene=reconstruct_pair(images[a],images[b],K)
        T_ba=np.linalg.inv(calibration['T_reference_camera']['CameraB'])
        if not scene['ok'] or not np.allclose(T_ba[:3,:3],scene["R_ba"],atol=2e-5) or not np.allclose(T_ba[:3,3],scene["t_ba"],atol=2e-5):
            raise ValueError("The video and saved rack camera pair do not agree")
        # Independent landmark validation set: designate entire image blocks so
        # adjacent corners of the same fixture cannot appear in both fit and test.
        xyz=np.vstack([fixed['points'],scene['points']])
        uv=np.vstack([fixed['uv_a'],scene['uv_a']])
        tile=np.floor(uv/32).astype(int)
        validation=(tile[:,0]*13+tile[:,1]*7)%6==0
        all_ids=np.arange(len(xyz))
        poses,metrics,tracks={}, {}, {}
        for direction in (-1,1):
            prev=a
            xy=uv.copy()
            ids=all_ids.copy()
            for idx in ([i for i in train if i<a][::-1] if direction<0 else [i for i in train if i>=a]):
                if idx!=prev:
                    xy,valid=track(grays[prev],grays[idx],xy)
                    ids=ids[valid]
                tracks[idx]=(ids.copy(),xy.copy())
                prev=idx
                anchor=np.eye(4) if idx==a else T_ba if idx==b else None
                pose,metrics[idx]=fit_camera(idx,ids,xy,xyz,validation,K,anchor)
                if pose is not None:
                    poses[idx]=pose
        # Track from the nearest accepted training view to initialize this
        # holdout's camera. Never relay those observations to another image.
        for idx in held:
            neighbours=sorted(poses.keys() & set(train),key=lambda i:abs(i-idx))
            if not neighbours or abs(neighbours[0]-idx)>step:
                metrics[idx]=dict(reason="no nearby localized training view")
                continue
            ni=neighbours[0]
            ids,xy=tracks[ni]
            dest,valid=track(grays[ni],grays[idx],xy)
            pose,metrics[idx]=fit_camera(idx,ids[valid],dest,xyz,validation,K)
            if pose is not None:
                poses[idx]=pose
        if a not in poses or b not in poses or len(poses)<12:
            raise ValueError("Too few cameras met the rack pose checks")
        output.mkdir(parents=True,exist_ok=True)
        folder=output/"images";folder.mkdir(exist_ok=True)
        rows=[]
        train_good=sorted(i for i in poses if i in train)
        for idx in sorted(poses):
            im=read_rgb(cap,idx,1920)
            if im.shape[:2]!=(1920,1080):
                raise ValueError("Unexpected native dimensions")
            rel=f"images/{idx:06d}.jpg"
            ok,encoded=cv2.imencode(".jpg",cv2.cvtColor(im,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,96])
            if not ok:
                raise IOError(f"Failed to encode {rel}")
            encoded.tofile(str(output/rel))
            H=poses[idx]
            row=dict(frame=idx,path=rel,split="train" if idx in train else "holdout",
                     time_s=idx/fps,T_camera_rack=H.tolist(),camera_center_rack=(-H[:3,:3].T@H[:3,3]).tolist(),
                     pose_quality=metrics[idx])
            if idx in held:
                row['holdout_type']='temporal_interpolation' if train_good[0]<idx<train_good[-1] else 'boundary'
            rows.append(row)
        native_K=np.diag([2.,2.,1.])@K
        native_K[:2,2]+=.5
        manifest=dict(video=Path(video).name,reference_frame=a,map_partner_frame=b,
                      image_size_wh=[1080,1920],K=native_K.tolist(),K_at_540x960=K.tolist(),
                      frames=rows,split_counts=dict(train=len(train_good),holdout=len(rows)-len(train_good)),
                      frame_range_attempted=[start,stop],frame_range_accepted=[rows[0]["frame"],rows[-1]["frame"]],
                      orientation="display upright, source rotation applied before saving",
                      camera_convention="p_camera = T_camera_rack @ p_rack. Both use X right, Y down, Z forward. One unit = frame-90 to frame-103 baseline.",
                      intrinsics_source="Assumed long-axis 65 deg pinhole FOV, zero distortion; principal point and focal lengths scaled for native pixel centers.",
                      pose_method="Fixed rack PLY and matched stereo map landmarks; forward/backward LK and PnP-RANSAC with LM refinement. Primary building frames 90 and 103 are training images.",
                      pose_validation="Independent spatial blocks (1/6), excluded from PnP. Metrics are in 540x960 tracking pixels, two native pixels per tracking pixel.",
                      split_policy="Every fourth gap between sampled training views supplies one held-out image. It is localized separately and never relays a feature into training. Held-out RGB is reserved for image quality evaluation.",
                      pose_denied_frames={str(i):v for i,v in metrics.items() if i not in poses},
                      seed_cloud="../rack_overview/scene.ply")
        temporary=output/"dataset.json.tmp"
        temporary.write_text(json.dumps(manifest,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding='utf-8')
        temporary.replace(output/"dataset.json")
        return manifest
    finally:
        cap.release()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video",default="agriculture.mp4")
    p.add_argument("--results",default="results")
    p.add_argument("--output",default="results/rack_gaussian")
    p.add_argument("--start",type=int,default=0)
    p.add_argument("--stop",type=int,default=240)
    p.add_argument("--step",type=int,default=4)
    args=p.parse_args()
    cv2.setNumThreads(4)
    result=make_dataset(args.video,args.results,args.output,args.start,args.stop,args.step)
    print(result['split_counts'],result['frame_range_accepted'])
