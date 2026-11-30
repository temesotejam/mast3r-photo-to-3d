"""CPU implementations of the two matching operators and the single-pose Sim(3) API.

Matching is adapted from MASt3R-SLAM by Riku Murai, Eric Dexheimer and
Andrew J. Davison, revision e6f4e3d474fad0e11f561482012be864ba8c3f17.
This adaptation is distributed under CC BY-NC-SA 4.0:
https://creativecommons.org/licenses/by-nc-sa/4.0/
"""

import torch
import torch.nn.functional as F


def interpolate(image, uv):
    """Bilinearly sample B x H x W x C at interior pixel coordinates."""
    batch = torch.arange(len(image))[:, None]
    x, y = uv.floor().long().unbind(-1)
    dx, dy = (uv - uv.floor()).unsqueeze(-1).unbind(-2)
    top = torch.lerp(image[batch, y, x], image[batch, y, x + 1], dx)
    bottom = torch.lerp(image[batch, y + 1, x], image[batch, y + 1, x + 1], dx)
    return torch.lerp(top, bottom, dy)


def iter_proj(rays, targets, initial, max_iter, lambda_init, cost_thresh):
    """Minimize per-pixel ray error with independently damped 2 x 2 steps."""
    upper = initial.new_tensor([rays.shape[2] - 2, rays.shape[1] - 2])
    def interior(uv):
        return torch.minimum(uv.clamp_min(1), upper)
    uv = interior(initial)
    damping = torch.full_like(uv[..., 0], lambda_init)
    accepted_cost = torch.full_like(damping, float("inf"))
    for _ in range(max_iter):
        ray, gx, gy = interpolate(rays, uv).split(3, dim=-1)
        residual = F.normalize(ray, dim=-1) - targets
        cost = residual.square().sum(-1)
        xx = gx.square().sum(-1) + damping
        xy = (gx * gy).sum(-1)
        yy = gy.square().sum(-1) + damping
        bx = -(gx * residual).sum(-1)
        by = -(gy * residual).sum(-1)
        det = xx * yy - xy.square()
        delta = torch.stack((yy * bx - xy * by, xx * by - xy * bx), dim=-1)
        nonsingular = torch.isfinite(det) & (det > 0)
        delta = delta / torch.where(nonsingular, det, 1.0)[..., None]
        candidate = interior(uv + torch.where(torch.isfinite(delta), delta, 0.0))
        new_ray = F.normalize(interpolate(rays[..., :3], candidate), dim=-1)
        new_cost = (new_ray - targets).square().sum(-1)
        improved = nonsingular & (new_cost < cost)
        uv = torch.where(improved[..., None], candidate, uv)
        accepted_cost = torch.where(improved, new_cost, cost)
        damping = torch.where(improved, damping * 0.1, damping * 10.0)
    return uv, accepted_cost < cost_thresh


def refine_matches(reference, queries, initial, radius, dilation_max):
    """Search the upstream sequence of dilated descriptor neighborhoods on CPU."""
    batch, height, width, _ = reference.shape
    reference = reference.float()
    queries = queries.float()
    # CUDA receives half-precision descriptors. Use float accumulation on CPU.
    result = initial.clone()
    batch_index = torch.arange(batch)[:, None]
    for start in range(0, queries.shape[1], 4096):
        section = slice(start, start + 4096)
        best = initial[:, section].clone()
        score = torch.full(best.shape[:2], torch.finfo(torch.float16).tiny)
        for dilation in range(dilation_max, 0, -1):
            u, v = best.unbind(-1)
            for dx in range(-radius, radius + 1):
                for dy in range(-radius, radius + 1):
                    x, y = u + dx * dilation, v + dy * dilation
                    inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
                    desc = reference[batch_index, y.clamp(0, height - 1), x.clamp(0, width - 1)]
                    dot = (desc * queries[:, section]).sum(-1)
                    improve = inside & (dot > score)
                    best = torch.where(improve[..., None], torch.stack((x, y), -1), best)
                    score = torch.where(improve, dot, score)
        result[:, section] = best
    return (result,)


class Sim3:
    """One camera-to-world similarity, stored as its homogeneous matrix."""

    def __init__(self, matrix):
        self.matrix = matrix

    @classmethod
    def Identity(cls, num, device="cpu", dtype=torch.float32):
        if num != 1:
            raise ValueError("The sequential tracker expects one camera pose")
        return cls(torch.eye(4, device=device, dtype=dtype))

    def inv(self):
        return Sim3(torch.linalg.inv(self.matrix))

    def __mul__(self, other):
        return Sim3(self.matrix @ other.matrix)

    def act(self, points):
        return points @ self.matrix[:3, :3].T + self.matrix[:3, 3]

    def retr(self, tangent):
        translation, rotation, scale = tangent.reshape(7).split([3, 3, 1])
        x, y, z = rotation
        s = scale[0]
        generator = torch.zeros_like(self.matrix)
        generator[:3, :3] = torch.stack((s, -z, y, z, s, -x, -y, x, s)).reshape(3, 3)
        generator[:3, 3] = translation
        return Sim3(torch.linalg.matrix_exp(generator) @ self.matrix)
