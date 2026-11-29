"""Numerical CPU checks for known pixels and a known similarity transform."""
import math

import torch
import torch.nn.functional as F
from cpu_ops import Sim3, iter_proj, refine_matches


def check_projection():
    y, x = torch.meshgrid(torch.arange(7.), torch.arange(9.), indexing="ij")
    image = F.normalize(torch.stack((x - 4, y - 3, torch.full_like(x, 10)), -1), dim=-1)
    gy, gx = torch.gradient(image, dim=(0, 1))
    packed = torch.cat((image, gx, gy), -1)[None]
    goal = torch.tensor([[[5., 3.], [2., 4.]]])
    rays = image[goal[0, :, 1].long(), goal[0, :, 0].long()][None]
    initial = torch.tensor([[[4., 3.], [3., 3.]]])
    result, valid = iter_proj(packed, rays, initial, 10, 1e-8, 1e-6)
    torch.testing.assert_close(result, goal, atol=1e-4, rtol=0)
    assert valid.all()


def check_descriptors():
    desc = torch.eye(25).reshape(1, 5, 5, 25).half()
    query = desc[0, [2, 1], [4, 1]][None]
    start = torch.tensor([[[2, 2], [3, 2]]])
    positions, = refine_matches(desc, query, start, 2, 2)
    assert positions.tolist() == [[[4, 2], [1, 1]]]


def check_similarity():
    identity = Sim3.Identity(1)
    transform = identity.retr(torch.tensor([[0., 0., 0., 0., 0., math.pi/2, math.log(2)]]))
    p = torch.tensor([[1., 0., 0.]])
    torch.testing.assert_close(transform.act(p), torch.tensor([[0., 2., 0.]]), atol=1e-5, rtol=1e-5)
    translation = identity.retr(torch.tensor([[1., 2., 3., 0., 0., 0., 0.]]))
    combined = translation * transform
    torch.testing.assert_close(combined.inv().act(combined.act(p)), p, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    check_projection()
    check_descriptors()
    check_similarity()
    print("Known ray, descriptor and similarity cases passed")
