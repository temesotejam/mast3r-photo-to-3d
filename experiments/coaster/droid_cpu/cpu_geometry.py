"""Inference-only SE(3) and correlation operations for the DROID-SLAM CPU experiment."""
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation


def skew(w):
    x, y, z = np.moveaxis(w, -1, 0)
    zero = np.zeros_like(x)
    return np.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).reshape(*w.shape[:-1], 3, 3)


def left_jacobian(w):
    W = skew(w)
    a = np.linalg.norm(w, axis=-1)[..., None, None]
    safe = np.maximum(a, 1e-10)
    b = np.where(a < 1e-4, .5 - a*a/24, (1 - np.cos(a))/safe**2)
    c = np.where(a < 1e-4, 1/6 - a*a/120, (a - np.sin(a))/safe**3)
    return np.eye(3) + b*W + c*(W @ W)


def rotate(q, xyz):
    v, p = torch.broadcast_tensors(q[..., :3], xyz)
    cross = 2 * torch.linalg.cross(v, p)
    return p + q[..., 3:] * cross + torch.linalg.cross(v, cross)


class SE3:
    manifold_dim = 6

    def __init__(self, data):
        self.data = data

    @classmethod
    def Identity(cls, *shape, **kwargs):
        data = torch.zeros((*shape, 7), **kwargs)
        data[..., -1] = 1
        return cls(data)

    def __getitem__(self, index):
        return SE3(self.data[index])

    def inv(self):
        q = self.data[..., 3:].clone()
        q[..., :3] *= -1
        return SE3(torch.cat((rotate(q, -self.data[..., :3]), q), -1))

    def __mul__(self, rhs):
        q = self.data[..., 3:]
        t = self.data[..., :3]
        if isinstance(rhs, SE3):
            other = rhs.data[..., 3:]
            a, b = torch.broadcast_tensors(q[..., :3], other[..., :3])
            v = q[..., 3:] * b + other[..., 3:] * a + torch.linalg.cross(a, b)
            w = q[..., 3:] * other[..., 3:] - (a*b).sum(-1, keepdim=True)
            return SE3(torch.cat((rotate(q, rhs.data[..., :3])+t, F.normalize(torch.cat((v,w),-1),dim=-1)), -1))
        if rhs.shape[-1] == 4:
            return torch.cat((rotate(q, rhs[..., :3]) + t * rhs[..., 3:], rhs[..., 3:]), -1)
        return rotate(q, rhs) + t

    @classmethod
    def exp(cls, tangent):
        x = tangent.detach().numpy().astype(np.float64)
        w = x[..., 3:]
        q = Rotation.from_rotvec(w.reshape(-1,3)).as_quat().reshape(*w.shape[:-1],4)
        t = (left_jacobian(w) @ x[..., :3,None])[..., 0]
        return cls(torch.as_tensor(np.concatenate((t,q),-1), dtype=tangent.dtype))

    def log(self):
        x = self.data.detach().numpy().astype(np.float64)
        w = Rotation.from_quat(x[..., 3:].reshape(-1,4)).as_rotvec().reshape(*x.shape[:-1],3)
        t = np.linalg.solve(left_jacobian(w), x[..., :3,None])[...,0]
        return torch.as_tensor(np.concatenate((t,w),-1), dtype=self.data.dtype)


class Sim3:
    """Type marker imported by upstream geometry. This runner evaluates SE(3) only."""
    def __init__(self, *args):
        raise NotImplementedError("The monocular DROID model optimizes SE(3)")


def cat(poses, dim=0):
    return SE3(torch.cat([p.data for p in poses], dim))


def scatter_sum(x, index, dim=1, dim_size=None):
    shape = list(x.shape)
    shape[dim] = int(index.max())+1 if dim_size is None else dim_size
    return x.new_zeros(shape).index_add_(dim, index, x)


def scatter_mean(x, index, dim=1):
    result = scatter_sum(x, index, dim)
    shape = [1] * x.ndim
    shape[dim] = -1
    return result / index.bincount(minlength=result.shape[dim]).clamp_min(1).view(shape)


def corr_index_forward(volume, coords, radius):
    n,h,w,ht,wd = volume.shape
    offsets = torch.arange(-radius, radius+1, dtype=coords.dtype)
    dx,dy = torch.meshgrid(offsets,offsets,indexing="ij")
    uv = coords.permute(0,2,3,1)[...,None,None,:] + torch.stack((dx,dy),-1)
    # align_corners=False maps pixel centers correctly even for one-pixel pyramid levels.
    grid = (uv+.5) * uv.new_tensor([2/wd,2/ht]) - 1
    d = len(offsets)
    sampled = F.grid_sample(volume.reshape(-1,1,ht,wd),grid.reshape(-1,d,d,2),align_corners=False)
    return (sampled.reshape(n,h,w,d,d).permute(0,3,4,1,2).contiguous(),)


def altcorr_forward(f1,f2,coords,ii,jj,radius):
    b,m,_,h,w = coords.shape
    ht,wd = f2.shape[-2:]
    output = []
    for start in range(0,m,8):
        ids = slice(start,start+8)
        first = f1[:,ii[ids]].flatten(-2)
        second = f2[:,jj[ids]].flatten(-2)
        vol = (first.transpose(-1,-2) @ second) / 16
        c, = corr_index_forward(vol.reshape(-1,h,w,ht,wd),coords[:,ids].reshape(-1,2,h,w),radius)
        output.append(c.reshape(b,-1,*c.shape[1:]))
    return (torch.cat(output,1),)
