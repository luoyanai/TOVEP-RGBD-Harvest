"""Render the trained SH0/SH1 PLY using perspective-projected 3D covariance.

The CPU renderer uses NumPy and Numba. The input T_camera_rack maps points from
the Gaussian PLY world into a right/down/forward optical camera. Returned RGB
uses byte units, and opacity and optional background use the [0, 1] range.
"""
from pathlib import Path

import numpy as np
from numba import njit, prange


def load_gaussians(path):
    with Path(path).open("rb") as stream:
        if stream.readline().strip() != b"ply" or stream.readline().strip() != b"format binary_little_endian 1.0":
            raise ValueError("Expected a binary little-endian Gaussian PLY")
        fields, count = [], None
        for raw in stream:
            words = raw.decode("ascii").strip().split()
            if words[:2] == ["element", "vertex"]:
                count = int(words[2])
            elif words[:1] == ["property"]:
                if words[1] not in ("float", "float32"):
                    raise ValueError("Expected single-precision Gaussian properties")
                fields.append((words[2], "<f4"))
            elif words == ["end_header"]:
                break
        if not count:
            raise ValueError("No Gaussian vertices")
        records = np.fromfile(stream, dtype=fields, count=count)
    if len(records) != count:
        raise ValueError("Incomplete Gaussian PLY")

    def stack(names):
        values = np.column_stack([records[name] for name in names])
        if not np.isfinite(values).all():
            raise ValueError("Non-finite Gaussian parameters")
        return values

    means = stack(("x", "y", "z"))
    dc = stack(f"f_dc_{j}" for j in range(3))
    names = sorted((n for n in records.dtype.names if n.startswith("f_rest_")),
                   key=lambda n:int(n.rsplit("_", 1)[1]))
    if len(names) not in (0, 9):
        raise ValueError("This renderer handles SH degree 0 or 1")
    sh = stack(names).reshape(-1, 3, 3) if names else None
    quat = stack(f"rot_{j}" for j in range(4))
    norm = np.linalg.norm(quat, axis=1, keepdims=True)
    if (norm <= 1e-10).any():
        raise ValueError("Invalid zero quaternion")
    w, x, y, z = (quat / norm).T
    rotation = np.stack([1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
                         2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
                         2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)], axis=1).reshape(-1,3,3)
    axis_vectors = rotation * np.exp(stack(f"scale_{j}" for j in range(3)))[:, None, :]
    opacities = 1/(1+np.exp(-np.clip(records["opacity"], -50, 50)))
    return dict(means=means, covariance=axis_vectors @ axis_vectors.transpose(0, 2, 1),
                base_rgb=dc*np.float32(.2820947918)+.5, sh1=sh, opacity=opacities)


@njit(cache=True)
def _tile_indices(bounds, offsets, tile_width, tile_cols):
    index = np.empty(offsets[-1], dtype=np.int32)
    cursor = offsets[:-1].copy()
    for i in range(len(bounds)):
        left, top, right, bottom = bounds[i]
        for ty in range(top//tile_width, bottom//tile_width+1):
            for tx in range(left//tile_width, right//tile_width+1):
                tile = ty*tile_cols+tx
                index[cursor[tile]] = i
                cursor[tile] += 1
    return index


@njit(cache=True)
def _prefix(bounds, size, tile_width):
    w, h = size
    cols, rows = (w+tile_width-1)//tile_width, (h+tile_width-1)//tile_width
    counts = np.zeros(cols*rows+1, dtype=np.int32)
    for i in range(len(bounds)):
        left, top, right, bottom = bounds[i]
        for ty in range(top//tile_width, bottom//tile_width+1):
            for tx in range(left//tile_width, right//tile_width+1):
                counts[1+ty*cols+tx] += 1
    offsets = np.cumsum(counts)
    return offsets, _tile_indices(bounds, offsets, tile_width, cols)


@njit(cache=True, parallel=True, fastmath=True)
def _raster(size, xy, conic, opacity, color, bounds, background, tile=16):
    w, h = size
    cols = (w+tile-1)//tile
    offsets, index = _prefix(bounds, size, tile)
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    trans = np.ones((h, w), dtype=np.float32)
    for t in prange(len(offsets)-1):
        left, top = (t%cols)*tile, (t//cols)*tile
        right, bottom = min(w-1,left+tile-1), min(h-1,top+tile-1)
        for k in range(offsets[t],offsets[t+1]):
            i = index[k]
            x0, y0, x1, y1 = bounds[i]
            a,b,c = conic[i]
            u,v = xy[i]
            for y in range(max(y0,top),min(y1,bottom)+1):
                dy=y+.5-v
                for x in range(max(x0,left),min(x1,right)+1):
                    if trans[y,x] <= 1e-4:
                        continue
                    dx=x+.5-u
                    sigma=.5*(a*dx*dx+c*dy*dy)+b*dx*dy
                    alpha=min(.999,opacity[i]*np.exp(-sigma))
                    if alpha < 1/255 or sigma<0:
                        continue
                    remaining=trans[y,x]*(1-alpha)
                    if remaining <= 1e-4:
                        trans[y,x]=1e-4
                        continue
                    weight=trans[y,x]*alpha
                    for channel in range(3):
                        rgb[y,x,channel]+=weight*color[i,channel]
                    trans[y,x]=remaining
        for y in range(top,bottom+1):
            for x in range(left,right+1):
                for channel in range(3):
                    rgb[y,x,channel]+=trans[y,x]*background[channel]
    return rgb, 1-trans


def render_gaussians(model, K, T_camera_rack, size_wh, background=(0,0,0)):
    w,h=map(int,size_wh)
    K=np.asarray(K,np.float32)
    transform=np.asarray(T_camera_rack,np.float32)
    if w<=0 or h<=0 or K.shape!=(3,3) or transform.shape!=(4,4):
        raise ValueError("Expected positive width and height, 3×3 K, and 4×4 T_camera_rack")
    R,t=transform[:3,:3],transform[:3,3]
    camera=model["means"] @ R.T + t
    active=np.flatnonzero((camera[:,2]>.01) & (model["opacity"]>=1/255))
    active=active[np.argsort(camera[active,2],kind="stable")]
    cam=camera[active]
    uv=cam[:,:2]/cam[:,2,None]
    focal=np.array([K[0,0],K[1,1]])
    center=K[:2,2]
    xy=uv*focal+center
    field=np.array([w,h],np.float32)
    clamped=np.clip(uv,(-.15*field-center)/focal,(1.15*field-center)/focal)
    jac=np.zeros((len(cam),2,3),np.float32)
    jac[:,0,0],jac[:,1,1]=focal[0]/cam[:,2],focal[1]/cam[:,2]
    jac[:,:,2]=-clamped*focal/cam[:,2,None]
    P=jac @ R
    s=P @ model["covariance"][active] @ P.transpose(0,2,1)
    a,b,c=s[:,0,0]+.3,s[:,0,1],s[:,1,1]+.3
    det=a*c-b*b
    radii=np.sqrt(np.maximum(0, 2*np.log(255*model["opacity"][active,None])*
                                      np.column_stack([a,c])))
    low=np.ceil(xy-radii-.5); high=np.floor(xy+radii-.5)
    visible=(det>1e-10)&(high[:,0]>=0)&(high[:,1]>=0)&(low[:,0]<w)&(low[:,1]<h)
    bounds=np.column_stack([np.clip(low[visible],0,[w-1,h-1]),
                            np.clip(high[visible],0,[w-1,h-1])]).astype(np.int32)
    conic=np.column_stack([c[visible],-b[visible],a[visible]])/det[visible,None]
    ids=active[visible]
    color=model["base_rgb"][ids]
    if model["sh1"] is not None:
        direction=model["means"][ids]+R.T@t
        direction/=np.linalg.norm(direction,axis=1,keepdims=True)
        basis=direction[:,[1,2,0]]*np.array([-.488602512,.488602512,-.488602512],np.float32)
        color=color+np.einsum("nck,nk->nc",model["sh1"][ids],basis)
    rgb,alpha=_raster((w,h),xy[visible],conic,model["opacity"][ids],np.maximum(color,0),
                      bounds,np.asarray(background,dtype=np.float32))
    return np.uint8(np.clip(rgb*255+.5,0,255)),alpha
