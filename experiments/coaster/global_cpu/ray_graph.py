"""Float64 CPU ray/distance Gauss-Newton for the upstream two-way Sim(3) factor graph.

Objective from MASt3R-SLAM, e6f4e3d (CC BY-NC-SA 4.0), R. Murai et al.
Both endpoint increments act in the world frame; the first pose is fixed.
"""
import numpy as np
from scipy.linalg import expm
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.sparse.linalg import MatrixRankWarning
import warnings
import torch
from cpu_ops import Sim3


def crossmatrix(x):
    a,b,c = np.moveaxis(x,-1,0)
    z = np.zeros_like(a)
    return np.stack((z,-c,b,c,z,-a,-b,a,z),-1).reshape(*x.shape[:-1],3,3)


def exp_sim(v):
    m = np.zeros((4,4))
    m[:3,:3] = crossmatrix(v[3:6]) + np.eye(3)*v[6]
    m[:3,3] = v[:3]
    return expm(m)


def residual_jacobian(ti,tj,xi,xj):
    # d[i^-1 j Xj] / d(world left increment of j); i gives its negative.
    world = xj @ tj[:3,:3].T + tj[:3,3]
    inv = np.linalg.inv(ti[:3,:3])
    p = (world - ti[:3,3]) @ inv.T
    length = np.maximum(np.linalg.norm(p,axis=1),1e-12)
    measured = np.maximum(np.linalg.norm(xi,axis=1),1e-12)
    r = p/length[:,None]
    error = np.column_stack([r-xi/measured[:,None],length-measured])
    ray_grad = (np.eye(3)-r[:,:,None]*r[:,None,:])/length[:,None,None]
    g = np.concatenate([ray_grad,r[:,None,:]],axis=1) @ inv
    J = np.concatenate([g,g @ -crossmatrix(world),(g@world[:,:,None])],axis=2)
    return error,J


def prepare(graph,cfg):
    unique=graph.get_unique_kf_idx().tolist()
    mapping={v:k for k,v in enumerate(unique)}
    frames=[graph.frames[i] for i in unique]
    indices_i,indices_j,pairing,matching,quality=graph.prep_two_way_edges()
    edges=[]
    for n,(i,j) in enumerate(zip(indices_i.tolist(),indices_j.tolist())):
        ri,rj=graph.frames[i],graph.frames[j]
        idx=pairing[n].numpy()
        q=quality[n].flatten().numpy()
        good=(matching[n].flatten().numpy() & (q>cfg["Q_conf"]) &
              (ri.get_average_conf().flatten().numpy()[idx]>cfg["C_conf"]) &
              (rj.get_average_conf().flatten().numpy()>cfg["C_conf"]))
        if np.any(good):
            edges.append((mapping[i],mapping[j],ri.X_canon.numpy()[idx[good]],rj.X_canon.numpy()[good],q[good]))
    return unique,frames,edges


def solve(graph):
    cfg=graph.cfg
    if len(graph.ii)==0:
        return
    ids,frames,edges=prepare(graph,cfg)
    if not edges or len(ids)<=1:
        return
    poses=[f.T_WC.matrix.detach().numpy().astype(np.float64) for f in frames]
    sigma=np.array([cfg["sigma_ray"]]*3+[cfg["sigma_dist"]])
    offsets=np.arange(7)
    for _ in range(cfg["max_iters"]):
        blocks={}
        rhs=np.zeros((len(poses),7))
        for i,j,xi,xj,q in edges:
            e,J=residual_jacobian(poses[i],poses[j],xi,xj)
            w=q[:,None]/sigma**2
            w*=np.minimum(1,1.345/np.maximum(np.abs(e)*np.sqrt(w),1e-15))
            A=J.reshape(-1,7)
            weights=w.ravel()
            H=A.T @ (weights[:,None]*A)
            g=A.T @ (weights*e.ravel())
            rhs[j]+=g
            rhs[i]-=g
            for a,b,sign in ((i,i,1),(j,j,1),(i,j,-1),(j,i,-1)):
                if a and b:
                    key=(a-1,b-1)
                    blocks[key]=blocks.get(key,0.)+sign*H
        if not blocks:
            return
        rows=[]; cols=[]; values=[]
        for (a,b),H in blocks.items():
            rows.extend(np.repeat(7*a+offsets,7))
            cols.extend(np.tile(7*b+offsets,7))
            values.extend(H.ravel())
        length=7*(len(poses)-1)
        lhs=coo_matrix((values,(rows,cols)),shape=(length,length)).tocsc()
        with warnings.catch_warnings():
            warnings.simplefilter("error", MatrixRankWarning)
            try:
                delta=spsolve(lhs,-rhs[1:].ravel()).reshape(-1,7)
            except MatrixRankWarning:
                break
        if not np.isfinite(delta).all():
            break
        for k,step in enumerate(delta,1):
            poses[k]=exp_sim(step) @ poses[k]
        if np.linalg.norm(delta)<cfg["delta_norm"]:
            break
    for f,m in zip(frames,poses):
        f.T_WC=Sim3(torch.from_numpy(m.astype(np.float32)))
