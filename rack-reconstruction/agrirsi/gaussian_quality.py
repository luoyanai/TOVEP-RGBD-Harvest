"""Held-out view comparison for a learned Gaussian model in the rack camera frame."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .picking_overview import INK, MUTED, PAPER, RULE, fonts
from .rack_pose import read_cloud


def resized_K(K, old_wh, new_wh):
    scale = np.asarray(new_wh, dtype=float)/old_wh
    out = np.array(K, dtype=float)*np.r_[scale, 1][:, None]
    out[:2, 2] += (scale-1)/2
    return out


def baseline_render(points, colors, K, T, size, background=(0, 0, 0)):
    """Replicate the original viewer's opaque 2-px discs at long-side 960."""
    w, h = size
    local = points @ T[:3, :3].T + T[:3, 3]
    good = np.flatnonzero(local[:, 2] > .0001)
    proj = local[good] @ K.T
    xy = np.rint(proj[:, :2]/proj[:, 2:]).astype(int)
    radius = max(1, round(2*max(size)/960))
    u, v = xy.T
    depths = local[good, 2]
    zbuf = np.full(h*w, np.inf)
    rgb = np.zeros((h*w, 3), dtype=np.uint8)
    rgb[:] = background
    # NumPy's minimum.at resolves duplicate pixels both within and between offsets.
    for dy in range(-radius, radius+1):
        for dx in range(-radius, radius+1):
            if dx*dx+dy*dy > radius*radius:
                continue
            x, y = u+dx, v+dy
            inside = np.flatnonzero((x>=0)&(x<w)&(y>=0)&(y<h))
            ix = x[inside] + y[inside]*w
            np.minimum.at(zbuf, ix, depths[inside])
            nearer = zbuf[ix] == depths[inside]
            rgb[ix[nearer]] = colors[good[inside[nearer]]]
    return rgb.reshape(h,w,3), np.isfinite(zbuf).reshape(h,w)


def ssim_map(real, predicted):
    """11x11 RGB SSIM with sigma 1.5, averaged over the three sRGB channels."""
    a = real.astype(np.float32)/255.
    b = predicted.astype(np.float32)/255.
    def filt(im):
        return cv2.GaussianBlur(im,(11,11),1.5,borderType=cv2.BORDER_REFLECT_101)
    ma, mb = filt(a), filt(b)
    va, vb = np.maximum(filt(a*a)-ma*ma, 0), np.maximum(filt(b*b)-mb*mb,0)
    cov = filt(a*b)-ma*mb
    score = ((2*ma*mb+.01**2)*(2*cov+.03**2) /
             ((ma*ma+mb*mb+.01**2)*(va+vb+.03**2)))
    return np.mean(score,axis=2)


def scores(real, prediction, mask=None):
    if mask is not None and not mask.any():
        return None
    delta = real.astype(np.float32) - prediction.astype(np.float32)
    error = np.square(delta).mean(axis=2)
    structural = ssim_map(real,prediction)
    if mask is not None:
        error, structural = error[mask], structural[mask]
    mse = float(error.mean())
    return dict(pixels=int(error.size), mse=mse,
                psnr_db=float(10*np.log10(255**2/mse)) if mse else None,
                rgb_ssim=float(structural.mean()))


def project(xyz, K, T):
    camera = np.asarray(xyz) @ T[:3,:3].T + T[:3,3]
    if np.any(camera[:,2] <= 0):
        return None
    p = camera @ K.T
    return p[:,:2]/p[:,2:]


def crop_segment(xyz, K, T, size):
    """Use the same physical S02 interval, model and crop in all three images."""
    p = project(xyz,K,T)
    if p is None:
        return None
    wh = np.asarray(size)
    if np.any(p < 0) or np.any(p > wh-1):
        return None
    shoulder_direction = p[0]-p[1]
    # Include some of the fruit below the segment for visual orientation.
    center = p.mean(axis=0) + shoulder_direction*.48
    width = max(24, round(max(size)*.063))
    start = np.clip(np.rint(center-width/2).astype(int),0,wh-width)
    end = start+width
    return [*start.tolist(),*end.tolist()], p


def stem_profile(image, ends, scale):
    """Check if a thin green ridge separates from both flanks at the projected stem."""
    axis = ends[1]-ends[0]
    normal = np.array([-axis[1],axis[0]])/np.linalg.norm(axis)
    center = ends[0]+np.linspace(.12,.88,15)[:,None]*axis
    offset = np.arange(-5.,5.01,.5)
    xy = center[:,None,:]+scale*offset[None,:,None]*normal
    rgb = cv2.remap(image.astype(np.float32),xy[:,:,0].astype('f'),
                    xy[:,:,1].astype('f'),cv2.INTER_LINEAR)
    profile = (rgb[:,:,1]-.5*(rgb[:,:,0]+rgb[:,:,2])).mean(axis=0)
    contrast = np.max(profile[np.abs(offset)<=1.5]) - max(
        np.mean(profile[offset<=-3.5]),np.mean(profile[offset>=3.5]))
    return dict(contrast_rgb8=float(contrast),ridge_present=bool(contrast>=4.))


def compare_view(real, models, cover, bounds, projected, size):
    common = cover['baseline'] & cover['gaussian']
    result = dict(coverage={k:float(v.mean()) for k,v in cover.items()},
                  common_coverage=float(common.mean()), models={})
    if bounds is not None:
        x,y,x2,y2 = bounds
        thick = max(3,round(5*max(size)/960))
        band = np.zeros(size[::-1],np.uint8)
        cv2.line(band,tuple(np.rint(projected[0]).astype(int)),
                 tuple(np.rint(projected[1]).astype(int)),255,thick)
        result.update(stem_crop_xyxy=bounds,projected_segment_uv=projected.tolist(),
                      stem_band_width_px=thick,
                      real_stem_profile=stem_profile(real,projected,max(size)/960))
    for name,image in models.items():
        metrics=dict(full=scores(real,image))
        residual=real.astype(np.float32)-image.astype(np.float32)
        mse=float(np.mean(np.square(residual[common]))) if np.any(common) else None
        metrics['common_coverage_psnr_db']=float(10*np.log10(255**2/mse)) if mse else None
        if bounds is not None:
            metrics['stem_crop']=scores(real[y:y2,x:x2],image[y:y2,x:x2])
            metrics['stem_band']=scores(real[y:y2,x:x2],image[y:y2,x:x2],band[y:y2,x:x2]!=0)
            metrics['stem_profile']=stem_profile(image,projected,max(size)/960)
        result['models'][name]=metrics
    return result


def make_figure(path, evidence, meta, clip, images):
    f=fonts()
    page=Image.new('RGB',(1250,1000),PAPER)
    draw=ImageDraw.Draw(page)
    draw.text((25,21),'植架新视角重建对照',font=f['title'],fill=INK,anchor='lt')
    draw.text((27,88),f'留出实拍帧 {clip}  ·  同一相机位姿与内参  ·  {meta[0]} × {meta[1]} 像素评分',
              font=f['body'],fill=MUTED,anchor='lt')
    draw.line((26,136,1223,136),fill=RULE,width=2)
    xlist=(28,438,848)
    for idx,(x,title,img) in enumerate(zip(xlist,['真实视频','学习后的高斯场景','原始植架点云'],images)):
        draw.text((x,155),title,fill=INK,font=f['section'],anchor='lt')
        thumb=Image.fromarray(img)
        thumb.thumbnail((360,510),Image.Resampling.LANCZOS)
        u=x+(360-thumb.width)//2;v=203
        page.paste(thumb,(u,v))
        bounds=evidence.get('stem_crop_xyxy')
        if bounds:
            b=np.array(bounds)*np.tile([thumb.width/img.shape[1],thumb.height/img.shape[0]],2)
            rect=tuple(np.rint(b+np.tile([u,v],2)).astype(int))
            draw.rectangle(rect,outline='#153735',width=4)
            draw.rectangle(rect,outline='#ffd361',width=2)
            lo,hi,lo2,hi2=bounds
            crop=Image.fromarray(img[hi:hi2,lo:lo2]).resize((158,158),Image.Resampling.NEAREST)
            page.paste(crop,(x,750))
            draw.text((x+170,767),'S02 连接段',fill=INK,font=f['strong'])
            draw.text((x+170,808),'同区域放大',fill=MUTED,font=f['small'])
        if idx:
            values=evidence['models'][['gaussian','baseline'][idx-1]]['full']
            draw.text((x,935),f"{values['psnr_db']:.2f} dB   /   SSIM {values['rgb_ssim']:.3f}",fill=INK,font=f['strong'])
        else:
            draw.text((x,935),'画框标出局部评分区域',fill=MUTED,font=f['small'])
    page.save(path,quality=94,subsampling=0)


def aggregate(rows, name):
    result={}
    for area in ('full','stem_crop','stem_band'):
        data=[r['models'][name][area] for r in rows if r['models'][name].get(area)]
        if not data:
            continue
        n=sum(v['pixels'] for v in data)
        m=sum(v['mse']*v['pixels'] for v in data)/n
        result[area]=dict(frames=len(data), pixels=n,
                          pixel_weighted_psnr_db=float(10*np.log10(255**2/m)) if m else None,
                          mean_frame_psnr_db=float(np.mean([v['psnr_db'] for v in data])) if m else None,
                          mean_frame_ssim=float(np.mean([v['rgb_ssim'] for v in data])))
    common=[r['models'][name]['common_coverage_psnr_db'] for r in rows
            if r['models'][name]['common_coverage_psnr_db'] is not None]
    result['mean_common_coverage_psnr_db']=float(np.mean(common)) if common else None
    result['mean_coverage_fraction']=float(np.mean([r['coverage'][name] for r in rows]))
    observable=[r for r in rows if r.get('real_stem_profile',{}).get('ridge_present')]
    result['stem_profile']=dict(
        real_frames_with_ridge=[r['frame'] for r in observable],
        matching_frames_with_ridge=[r['frame'] for r in observable if
                                    r['models'][name]['stem_profile']['ridge_present']],
        mean_abs_contrast_error_on_real_ridges=float(np.mean([
            abs(r['real_stem_profile']['contrast_rgb8']-
                r['models'][name]['stem_profile']['contrast_rgb8']) for r in observable])) if observable else None)
    return result


def camera_blend(Ta,Tb,t):
    first,second=np.linalg.inv(Ta),np.linalg.inv(Tb)
    omega=cv2.Rodrigues(first[:3,:3].T@second[:3,:3])[0]
    R=first[:3,:3]@cv2.Rodrigues(t*omega)[0]
    mat=np.eye(4);mat[:3,:3]=R
    mat[:3,3]=(1-t)*first[:3,3]+t*second[:3,3]
    return np.linalg.inv(mat)


def animation(path, render, train, K, size, source_wh, nframes=36):
    # Traverse the middle 80% of captured positions with smooth transitions.
    ordered=sorted(train,key=lambda r:r['frame'])
    if len(ordered)<2: raise ValueError('At least two training cameras are required')
    Tlist=[np.array(f['T_camera_rack']) for f in ordered]
    centers=np.array([np.linalg.inv(T)[:3,3] for T in Tlist])
    distances=np.linalg.norm(np.diff(centers,axis=0),axis=1)
    if np.sum(distances)<=1.e-6:raise ValueError('No nonzero capture baseline for animation')
    cumulative=np.r_[0,np.cumsum(distances)]
    frames=[];positions=[]
    f=fonts()
    for i in range(nframes):
        t=.5017-.395*np.cos(2*np.pi*(i+.23)/nframes)
        arc=t*cumulative[-1]
        j=min(np.searchsorted(cumulative,arc,side='right')-1,len(Tlist)-2)
        blend=(arc-cumulative[j])/max(distances[j],1.e-10)
        T=camera_blend(Tlist[j],Tlist[j+1],blend)
        rgb,_=render(resized_K(K,source_wh,size),T,size)
        image=Image.fromarray(rgb);panel=Image.new('RGB',(size[0],size[1]+70),PAPER)
        panel.paste(image,(0,0));d=ImageDraw.Draw(panel)
        d.text((12,size[1]+7),'训练相机之间的虚拟视角',font=f['label'],fill=INK)
        d.text((12,size[1]+36),f"第 {ordered[j]['frame']} → {ordered[j+1]['frame']} 帧间  ·  {blend:.0%}",
               font=f['small'],fill=MUTED)
        frames.append(panel);positions.append(dict(training_frames=[ordered[j]['frame'],ordered[j+1]['frame']],
                                                     blend=blend,T_camera_rack=T.tolist()))
    palette=frames[0].quantize(colors=256,method=Image.Quantize.MEDIANCUT)
    ims=[im.quantize(palette=palette,dither=Image.Dither.NONE) for im in frames]
    ims[0].save(path,save_all=True,append_images=ims[1:],duration=160,loop=0,disposal=1,optimize=False)
    return dict(path=path.name,frames=nframes,duration_ms=160*nframes,size_wh=size,
                pose_source='Interpolated camera centers and rotations; each frame rendered from fitted Gaussians.',
                poses=positions)


def size_for(wh, long_side):
    return tuple(int(round(v*long_side/max(wh))) for v in wh)


def native_check_directory(directory):
    path=directory/'training.json'
    if not path.is_file():
        return None
    summary=json.loads(path.read_text(encoding='utf-8'))
    args=summary.get('parameters',[])
    if '--export-path' not in args:
        return None
    root=Path(args[args.index('--export-path')+1])/f"eval_{summary['steps']}"
    return root if root.is_dir() else None


def run(directory,cloud,segments,eval_long,animation_long,previous_renders=None):
    from .gaussian_render import load_gaussians, render_gaussians
    dataset_path=directory/'dataset.json'
    model_path=directory/'scene-splats.ply'
    data=json.loads(dataset_path.read_text(encoding='utf-8'))
    wh=np.asarray(data['image_size_wh'])
    train_summary_path=directory/'training.json'
    summary=json.loads(train_summary_path.read_text(encoding='utf-8')) if train_summary_path.is_file() else {}
    if eval_long is None:
        eval_long=min(int(max(wh)),int(summary.get('max_resolution',960)))
    K=np.asarray(data['K'],dtype=np.float64)
    size=size_for(wh,eval_long)
    evalK=resized_K(K,wh,size)
    # Brush scales the stored principal point directly and samples at x+.5,y+.5.
    # Our integer-pixel point projection uses the equivalent centre-index convention.
    brushK=K*np.r_[np.array(size)/wh,1.][:,None]
    baselineK=brushK.copy()
    baselineK[:2,2]-=.5
    records=sorted(data['frames'],key=lambda f:f['frame'])
    test=[r for r in records if r['split']=='holdout']
    train=[r for r in records if r['split']=='train']
    if not test or not train or {r['frame'] for r in train}&{r['frame'] for r in test}:
        raise ValueError('Expected disjoint nonempty train and holdout sets')
    fruit=json.loads(segments.read_text(encoding='utf-8'))
    region=next(r['candidate_interval_xyz'] for r in fruit['fruits'] if r['id']=='S02')
    if region is None:raise ValueError('Cannot measure missing S02 interval')
    model=load_gaussians(model_path)
    def render(cam,T,res):
        rasterK=cam.copy()
        rasterK[:2,2]-=(np.array(res)/wh-1)/2
        return render_gaussians(model,rasterK,T,res,background=(0,0,0))
    points,colors=read_cloud(cloud)
    rows=[]
    cached=None
    native_dir=native_check_directory(directory)
    native_rows=[]
    previous_rows=[]
    choices=[]
    for record in test:
        T=np.asarray(record['T_camera_rack'],dtype=float)
        px=crop_segment(region,evalK,T,size)
        if px:choices.append(record['frame'])
    if not choices:raise ValueError('S02 is not visible in any held-out frame')
    showcase=choices[len(choices)//2]
    for record in test:
        source=Path(record['path'])
        if not source.is_absolute():source=directory/source
        bgr=cv2.imread(str(source))
        if bgr is None:raise ValueError(f'Failed to decode withheld image {source}')
        img=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
        if tuple(img.shape[1::-1])!=tuple(wh):raise ValueError('Image/K geometry mismatch')
        real=cv2.resize(img,size,interpolation=cv2.INTER_AREA)
        T=np.asarray(record['T_camera_rack'],dtype=np.float64)
        gaussian,alpha=render(evalK,T,size)
        if gaussian.dtype!=np.uint8 or gaussian.shape!=real.shape:raise ValueError('Unexpected Gaussian framebuffer type')
        base,mask=baseline_render(points,colors,baselineK,T,size)
        px=crop_segment(region,evalK,T,size)
        bounds,uv=px if px else (None,None)
        index=record['frame']
        print(f'Evaluating held-out frame {index}',flush=True)
        metrics=compare_view(real,dict(gaussian=gaussian,baseline=base),
                             dict(gaussian=alpha>=.5,baseline=mask),bounds,uv,size)
        if native_dir is not None and eval_long==summary.get('max_resolution'):
            official=cv2.imread(str(native_dir/f'{index:06d}.png'))
            if official is None or tuple(official.shape[1::-1])!=size:
                raise ValueError('Native renderer check must use same checkpoint and size')
            official=cv2.cvtColor(official,cv2.COLOR_BGR2RGB)
            native_rows.append(dict(frame=index,versus_truth=scores(real,official),
                                    versus_re_render=scores(gaussian,official)))
        if previous_renders:
            prior=cv2.imread(str(previous_renders/f'{index:06d}.png'))
            if prior is None or tuple(prior.shape[1::-1])!=size:
                raise ValueError('Earlier-model output must be from the same view and resolution')
            prior=cv2.cvtColor(prior,cv2.COLOR_BGR2RGB)
            prior_stats=dict(frame=index,full=scores(real,prior))
            if bounds is not None:
                x,y,x2,y2=bounds
                prior_stats.update(stem_crop=scores(real[y:y2,x:x2],prior[y:y2,x:x2]),
                                   stem_profile=stem_profile(prior,uv,max(size)/960))
            previous_rows.append(prior_stats)
        rows.append(dict(frame=index,**metrics))
        if index==showcase:
            cached=metrics,[real,gaussian,base]
    make_figure(directory/'gaussian-comparison.jpg',cached[0],size,showcase,cached[1])
    def digest(path):
        obj=hashlib.sha256()
        with path.open('rb') as fp:
            for chunk in iter(lambda:fp.read(1<<20),b''):
                obj.update(chunk)
        return obj.hexdigest()
    quality=dict(schema_version=1,heldout_frames=[f['frame'] for f in test],
                 training_frames=[f['frame'] for f in train],source_wh=wh.tolist(),evaluation_wh=list(size),
                 K_evaluation=evalK.tolist(),K_gaussian_raster=brushK.tolist(),
                 K_baseline_integer_pixel=baselineK.tolist(),
                 dataset_sha256=digest(dataset_path),model_sha256=digest(model_path),
                 baseline_cloud_vertices=len(points),baseline_cloud_sha256=digest(cloud),
                 baseline='Opaque 2-px-radius circular surfels at 960px long side, z-buffered, radius scaled to evaluation resolution.',
                 region='S02 projected candidate interval, independently frozen from earlier multi-view geometry. Crop includes local background; band is a narrow projected-image corridor.',
                 ridge_test='Across the central 76% of the projected interval, sample 15 cross-sections and average G-(R+B)/2. Peak within ±1.5 px must exceed both flank means (3.5–5 px) by 4 sRGB8 units at 960 long side. An appearance proxy, not a new geometric measurement. Baseline gaps can affect this test.',
                 protocol='RGB sRGB PSNR peak 255; channel-averaged 11x11 Gaussian window SSIM (sigma 1.5). All pixels including black empty background in full/crop PSNR and SSIM. Common-coverage PSNR uses occupied surfels and Gaussian alpha >= 0.5. Uncalibrated camera poses are estimated from captured images.',
                 showcase_frame=showcase,showcase_rule='Temporal median among holdout images containing the S02 projected interval.',
                 aggregate={k:aggregate(rows,k) for k in ('gaussian','baseline')},per_frame=rows)
    if native_rows:
        quality['native_backend_check']=dict(
            method='Final-checkpoint Brush GPU PNGs independently compared with real images and our Gaussian rasterizer.',
            per_frame=native_rows)
    if previous_rows:
        quality['prior_model_same_resolution']=dict(
            description='Before native-resolution refinement, rendered at identical size, intrinsics and poses.',
            per_frame=previous_rows,
            full_pooled_psnr_db=float(10*np.log10(255**2/np.mean([r['full']['mse'] for r in previous_rows]))),
            mean_full_ssim=float(np.mean([r['full']['rgb_ssim'] for r in previous_rows])))
    output=directory/'quality.json'
    output.write_text(json.dumps(quality,indent=2,allow_nan=False),encoding='utf-8')
    quality['novel_view']=animation(directory/'gaussian-novel-view.gif',render,train,K,
                                    size_for(wh,animation_long),wh)
    output.write_text(json.dumps(quality,indent=2,allow_nan=False),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,default=Path('results/rack_gaussian'))
    parser.add_argument('--cloud',type=Path,default=Path('results/rack_overview/scene.ply'))
    parser.add_argument('--segments',type=Path,default=Path('results/rack_stems/rack-stem-segments.json'))
    parser.add_argument('--eval-long',type=int,help='Evaluation long side; defaults to the trained image size.')
    parser.add_argument('--animation-long',type=int,default=576)
    parser.add_argument('--previous-renders',type=Path,help='Optional matching-resolution held-out PNGs from the prior checkpoint')
    args=parser.parse_args()
    cv2.setNumThreads(2)
    run(args.directory,args.cloud,args.segments,args.eval_long,args.animation_long,args.previous_renders)
