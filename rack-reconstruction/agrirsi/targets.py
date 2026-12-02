"""Tool-frame convention for the stem-picking candidates."""
import numpy as np


def make_grasp_pose(candidate,K,depth=None,*,units='arbitrary',T_base_camera=None):
    K=np.asarray(K,dtype=float)
    uv=np.r_[candidate['center_px'],1.]
    ray=np.linalg.solve(K,uv)
    z=ray/np.linalg.norm(ray)
    axis=candidate.get('axis_to_calyx_px')
    d=np.r_[axis if axis is not None else [0,-1],0.]
    y=np.linalg.solve(K,d)
    y-=z*np.dot(y,z)
    y/=np.linalg.norm(y)
    R=np.column_stack([np.cross(y,z),y,z])
    result=dict(units=units,ray_camera_unit=z.tolist(),rotation_camera_tool=R.tolist(),
                orientation_source='view ray and estimated shoulder' if axis is not None else 'view ray and image up',
                position_camera=None,T_camera_tool=None,T_base_tool=None)
    if depth is not None:
        if not np.isfinite(depth) or depth<=0:
            raise ValueError('Expected a positive optical-axis depth')
        T=np.eye(4)
        T[:3,:3]=R
        T[:3,3]=ray*(depth/ray[2])
        result.update(position_camera=T[:3,3].tolist(),T_camera_tool=T.tolist())
        if T_base_camera is not None:
            if units!='m':
                raise ValueError('Base transform needs metric depth')
            result['T_base_tool']=(T_base_camera@T).tolist()
    return result
