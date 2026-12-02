"""Estimate and export relative two-view geometry in camera A coordinates."""
import json
from pathlib import Path

import cv2
import numpy as np


def reconstruct_pair(frame_a_rgb, frame_b_rgb, K):
    a,b=[cv2.cvtColor(f,cv2.COLOR_RGB2GRAY) for f in (frame_a_rgb,frame_b_rgb)]
    h,w=a.shape
    K=np.asarray(K,dtype=np.float64)
    def failed(reason):
        return dict(ok=False, reason=reason)
    if a.shape!=b.shape:
        raise ValueError("Both camera frames must use the same intrinsics and resolution")
    p=cv2.goodFeaturesToTrack(a,5000,.003,3,blockSize=5)
    if p is None or len(p)<40:
        return failed("insufficient image texture")
    opts=dict(winSize=(25,25),maxLevel=4)
    q,ok,_=cv2.calcOpticalFlowPyrLK(a,b,p,None,**opts)
    back,rev,_=cv2.calcOpticalFlowPyrLK(b,a,q,None,**opts)
    good=(ok[:,0]>0)&(rev[:,0]>0)&(np.linalg.norm(back[:,0]-p[:,0],axis=1)<.9)
    ua,ub=p[good,0],q[good,0]
    if len(ua)<40:
        return failed("insufficient consistent tracks")
    E,mask=cv2.findEssentialMat(ua,ub,K,cv2.RANSAC,.999,1.)
    if E is None or E.shape!=(3,3):
        return failed("ambiguous essential matrix")
    n,R,t,mask=cv2.recoverPose(E,ua,ub,K,mask=mask)
    if n<max(35,.35*len(ua)):
        return failed("weak cheirality or insufficient translation")
    ua,ub=ua[mask.ravel()>0],ub[mask.ravel()>0]
    P1=K@np.eye(3,4)
    P2=K@np.column_stack((R,t))
    hom=cv2.triangulatePoints(P1,P2,ua.T.astype(float),ub.T.astype(float))
    good=abs(hom[3])>1e-8
    xyz=(hom[:3,good]/hom[3,good]).T
    ua,ub=ua[good],ub[good]
    xyz_b=xyz@R.T+t.ravel()
    qa=xyz@K.T
    qb=xyz_b@K.T
    err=np.maximum(np.linalg.norm(qa[:,:2]/qa[:,2:]-ua,axis=1),
                   np.linalg.norm(qb[:,:2]/qb[:,2:]-ub,axis=1))
    center_b=(-R.T@t).ravel()
    rays_b=xyz-center_b
    dot=np.einsum('ij,ij->i',xyz,rays_b)/(np.linalg.norm(xyz,axis=1)*np.linalg.norm(rays_b,axis=1))
    angles=np.rad2deg(np.arccos(dot.clip(-1,1)))
    use=(xyz[:,2]>0)&(xyz_b[:,2]>0)&(angles>1.)&(err<1.6)&np.isfinite(xyz).all(axis=1)
    if use.sum()<35 or np.median(angles[use])<1.4:
        return failed("too few triangulations with sufficient parallax")
    xyz,ua,ub=xyz[use],ua[use],ub[use]
    cells=np.unique((ua[:,0]*6/w).astype(int)+6*(ua[:,1]*6/h).astype(int))
    if len(cells)<7:
        return failed("insufficient spatial coverage")
    pixel=np.rint(ua).astype(int)
    colors=frame_a_rgb[pixel[:,1].clip(0,h-1),pixel[:,0].clip(0,w-1)]
    return dict(ok=True,reason="verified",K=K,points=xyz,uv_a=ua,uv_b=ub,colors=colors,
                R_ba=R,t_ba=t.ravel(),image_size=(w,h),
                stats=dict(consistent_tracks=int(good.size),point_count=len(xyz),
                           occupied_grid_cells=len(cells),median_parallax_deg=float(np.median(angles[use])),
                           median_reprojection_px=float(np.median(err[use]))))


def _tuples(values):
    return ", ".join("("+", ".join(format(float(x),".7g") for x in row)+")" for row in values)


def export_scene(output_dir,scene,frame_a_rgb=None,pose=None):
    folder=Path(output_dir); folder.mkdir(parents=True,exist_ok=True)
    xyz=np.asarray(scene.get("surface_points",scene['points']))
    colors=np.asarray(scene.get("surface_colors",scene['colors']),np.uint8)
    with (folder/'scene.ply').open('w',encoding='ascii') as f:
        f.write("ply\nformat ascii 1.0\ncomment reference camera optical frame in baseline units\n")
        f.write(f"element vertex {len(xyz)}\nproperty float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        np.savetxt(f,np.column_stack([xyz,colors]),fmt="%.7g %.7g %.7g %d %d %d")
    D=np.diag([1.,-1.,-1.])
    size=scene['image_size']; K=scene['K']
    s=['#usda 1.0','(','    defaultPrim = "Orchard"','    upAxis = "Y"',')',
       'def Xform "Orchard"','{','    custom string lengthConvention = "unit camera baseline"',
       '    def Points "ScenePoints"','    {',
       '        point3f[] points = ['+_tuples(xyz@D)+']',
       '        color3f[] primvars:displayColor = ['+_tuples(colors/255.)+'] ( interpolation = "vertex" )',
       '        float[] widths = ['+str(round(float(np.median(xyz[:,2])/K[0,0]*3),6))+'] ( interpolation = "constant" )',
       '    }']
    cameras={}
    for name,R,t in [('CameraA',np.eye(3),np.zeros(3)),('CameraB',scene['R_ba'],scene['t_ba'])]:
        twc=np.eye(4); twc[:3,:3]=R.T; twc[:3,3]=-R.T@t
        cameras[name]=twc.tolist()
        usd=np.eye(4); usd[:3,:3]=D@twc[:3,:3]@D; usd[:3,3]=D@twc[:3,3]
        s.extend([f'    def Camera "{name}"','    {',
                  '        matrix4d xformOp:transform = ('+_tuples(usd.T)+')',
                  '        uniform token[] xformOpOrder = ["xformOp:transform"]',
                  '        float focalLength = 25',
                  f'        float horizontalAperture = {25*size[0]/K[0,0]:.7g}',
                  f'        float verticalAperture = {25*size[1]/K[1,1]:.7g}',
                  '    }'])
    if pose is not None and pose['position_camera'] is not None:
        p=D@pose['position_camera']; rot=D@pose['rotation_camera_tool']; length=.07*abs(p[2])
        seg=[]
        for i in range(3):
            seg.extend([p,p+rot[:,i]*length])
        s.extend(['    def BasisCurves "ToolXYZ"','    {','        uniform token type = "linear"',
                  '        int[] curveVertexCounts = [2, 2, 2]',
                  '        point3f[] points = ['+_tuples(seg)+']',
                  '        color3f[] primvars:displayColor = [(1,0,0),(0,1,0),(0,0,1)] ( interpolation = "uniform" )',
                  f'        float[] widths = [{length*.04:.7g}] ( interpolation = "constant" )',
                  '    }','    def Sphere "PickPoint"','    {',f'        double radius = {length*.10:.7g}',
                  '        double3 xformOp:translate = '+_tuples([p]),
                  '        uniform token[] xformOpOrder = ["xformOp:translate"]',
                  '        color3f[] primvars:displayColor = [(1,0.9,0.1)]','    }'])
    (folder/'scene.usda').write_text('\n'.join(s+['}'])+'\n',encoding='utf-8')
    metadata=dict(units="unit baseline",image_size_wh=size,K=K.tolist(),
                  T_reference_camera=cameras,usd_from_cv=D.tolist())
    (folder/'cameras.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    return dict(ply='scene.ply',usd='scene.usda',cameras='cameras.json')
