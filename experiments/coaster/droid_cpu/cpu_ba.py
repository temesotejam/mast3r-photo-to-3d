"""Monocular DROID inference kernels on CPU. Pose blocks use a sparse Schur solve.

Adapted from Princeton Vision & Learning Lab's DROID-SLAM (BSD-3-Clause).
See LICENSE-upstream in this directory for the original notice.
"""
from collections import defaultdict
import numpy as np
import torch
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation
from cpu_geometry import SE3, skew


def camera_arrays(poses, disps, intrinsics, n):
    p = poses[:n].numpy()
    rotation = Rotation.from_quat(p[:,3:]).as_matrix().astype(np.float32)
    h,w = disps.shape[-2:]
    fx,fy,cx,cy = intrinsics.numpy()
    y,x = np.mgrid[:h,:w].astype(np.float32)
    rays = np.stack(((x-cx)/fx,(y-cy)/fy,np.ones_like(x)),-1).reshape(-1,3)
    return rotation,p[:,:3],rays,disps[:n].numpy().reshape(n,-1)


def frame_distance(poses,disps,intrinsics,ii,jj,beta):
    n = int(torch.maximum(ii.max(),jj.max()))+1
    R,t,rays,depths = camera_arrays(poses,disps,intrinsics,n)
    fx,fy,cx,cy = intrinsics.numpy()
    base = rays[:,:2] * [fx,fy]
    distances = []
    for start in range(0,len(ii),64):
        i,j = ii[start:start+64].numpy(),jj[start:start+64].numpy()
        rot = R[j] @ R[i].transpose(0,2,1)
        shift = (t[j] - (rot @ t[i,:,None])[...,0])[:,None,:] * depths[i,:,None]
        num = np.zeros(len(i))
        den = np.zeros(len(i))
        for amount,xyz in [(beta,rays @ rot.transpose(0,2,1) + shift),(1-beta,rays+shift)]:
            z = xyz[...,2]
            valid = z > .25
            uv = xyz[...,:2] / np.where(valid,z,1)[...,None] * [fx,fy]
            num += amount * np.where(valid,np.linalg.norm(uv-base,axis=-1),0).sum(-1)
            den += amount * valid.sum(-1)
        distances.extend(np.where(den >= .75*len(rays),num/np.maximum(den,1),1000))
    return torch.tensor(distances,dtype=torch.float32)


def linearize(rot,trans,rays,disp,f):
    fx,fy,cx,cy = f
    xyz = rays @ rot.T + disp[:,None] * trans
    Z = xyz[:,2]
    valid = Z > .25
    inv = np.where(valid,1/np.maximum(Z,.25),0)
    x,y = xyz[:,0]*inv,xyz[:,1]*inv
    d = disp*inv
    zero = np.zeros_like(d)
    Jx = fx*np.stack((d,zero,-x*d,-x*y,1+x*x,-y),-1)
    Jy = fy*np.stack((zero,d,-y*d,-1-y*y,x*y,x),-1)
    J = np.stack((Jx,Jy),1)
    adjoint = np.zeros((6,6),dtype=rot.dtype)
    adjoint[:3,:3] = adjoint[3:,3:] = rot
    adjoint[:3,3:] = skew(trans) @ rot
    Jz = np.stack((fx*inv*(trans[0]-x*trans[2]),fy*inv*(trans[1]-y*trans[2])),-1)
    return np.stack((fx*x+cx,fy*y+cy),-1), -J @ adjoint,J,Jz,valid


def ba(poses,disps,intrinsics,depth_sensor,target,weight,eta,ii,jj,t0,t1,iterations,lm,ep,motion_only):
    if ii.eq(jj).any() or torch.any(depth_sensor[:t1] > 0):
        raise ValueError("This CPU adapter supports monocular RGB inputs")
    n = max(t1, int(torch.maximum(ii.max(),jj.max()))+1)
    src,dst = ii.numpy(),jj.numpy()
    sources = np.unique(src)
    hw = disps.shape[-1] * disps.shape[-2]
    target = target.permute(0,2,3,1).reshape(-1,hw,2).numpy()
    weight = weight.permute(0,2,3,1).reshape(-1,hw,2).numpy() * .001
    prior = eta.numpy().reshape(-1,hw)
    f = intrinsics.numpy()
    for _ in range(iterations):
        R,t,rays,disparities = camera_arrays(poses,disps,intrinsics,n)
        H = defaultdict(lambda: np.zeros((6,6),dtype=np.float64))
        rhs = np.zeros((t1-t0,6),dtype=np.float64)
        depth_systems = []
        for pos,i in enumerate(sources):
            C = prior[pos].copy() if not motion_only else None
            w = np.zeros(hw,np.float32)
            cross = {}
            for edge in np.flatnonzero(src == i):
                j = dst[edge]
                rot = R[j] @ R[i].T
                trans = t[j] - rot @ t[i]
                uv,Ji,Jj,Jz,valid = linearize(rot,trans,rays,disparities[i],f)
                r = target[edge] - uv
                wt = weight[edge] * valid[:,None]
                variable = [(idx-t0,J) for idx,J in ((i,Ji),(j,Jj)) if t0 <= idx < t1]
                for a,J in variable:
                    JT = (J*wt[:,:,None]).reshape(-1,6).T
                    rhs[a] += JT @ r.ravel()
                    for b,K in variable:
                        H[a,b] += JT @ K.reshape(-1,6)
                    if not motion_only:
                        val = np.einsum("pdc,pd->cp",J,wt*Jz)
                        cross[a] = val if a not in cross else cross[a]+val
                if not motion_only:
                    C += (wt*Jz*Jz).sum(-1)
                    w += (wt*Jz*r).sum(-1)
            if not motion_only:
                inv = 1/np.maximum(C,1e-12)
                for a,E in cross.items():
                    EQ = E*inv
                    rhs[a] -= EQ @ w
                    for b,D in cross.items():
                        H[a,b] -= EQ @ D.T
                depth_systems.append((i,inv,w,cross))
        M = t1-t0
        block_ids = np.asarray(list(H),dtype=int).reshape(-1,2)
        block_val = np.asarray(list(H.values()))
        ix = np.arange(6)
        rows = np.broadcast_to(block_ids[:,0,None,None]*6+ix[None,:,None],block_val.shape)
        cols = np.broadcast_to(block_ids[:,1,None,None]*6+ix[None,None,:],block_val.shape)
        A = sparse.coo_matrix((block_val.ravel(),(rows.ravel(),cols.ravel())),shape=(6*M,6*M)).tocsc()
        A.setdiag(A.diagonal()*(1+lm)+ep)
        dx = spsolve(A,rhs.ravel()).reshape(M,6)
        if not np.isfinite(dx).all():
            raise ValueError("Singular or non-finite pose system")
        poses[t0:t1] = (SE3.exp(torch.tensor(dx,dtype=torch.float32))*SE3(poses[t0:t1])).data
        for i,inv,w,cross in depth_systems:
            for a,E in cross.items():
                w -= dx[a] @ E
            disparities[i] += inv*w
