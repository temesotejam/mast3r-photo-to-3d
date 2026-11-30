"""Check the CPU operators with known projection, pixel order and pose updates."""
import numpy as np
import torch
from cpu_geometry import SE3, corr_index_forward, altcorr_forward
from cpu_ba import ba, frame_distance, linearize


def main():
    torch.manual_seed(3)
    tangents=torch.randn(3,6)*.2
    G=SE3.exp(tangents)
    torch.testing.assert_close(G.log(),tangents,rtol=1e-4,atol=1e-5)
    torch.testing.assert_close((G*G.inv()).data,SE3.Identity(3).data,atol=1e-5,rtol=0)
    fmap=torch.randn(1,2,4,5,7)
    y,x=torch.meshgrid(torch.arange(5.),torch.arange(7.),indexing="ij")
    coords=torch.stack((x+.25,y+.5))[None]
    vol=(fmap[:,0].flatten(2).transpose(1,2)@fmap[:,1].flatten(2)/16).reshape(1,5,7,5,7)
    a,=corr_index_forward(vol,coords,1)
    b,=altcorr_forward(fmap,fmap,coords[:,None],torch.tensor([0]),torch.tensor([1]),1)
    torch.testing.assert_close(a,b[:,0])
    vals=vol[0,2,3]
    expected=.375*vals[2,4]+.125*vals[2,5]+.375*vals[3,4]+.125*vals[3,5]
    torch.testing.assert_close(a[0,2,1,2,3],expected)
    K=torch.tensor([20.,20.,3.,2.]); poses=SE3.Identity(2).data
    disp=torch.ones(2,5,7)
    ii,jj=torch.tensor([0]),torch.tensor([1])
    target=torch.stack((x+1,y))[None]
    ba(poses,disp,K,disp*0,target,torch.ones_like(target),disp[:1]*.1,ii,jj,1,2,8,.0001,1e-5,True)
    assert abs(float(poses[1,0])-.05)<.003, poses
    torch.testing.assert_close(frame_distance(poses,disp,K,ii,jj,0.3),torch.ones(1),atol=.02,rtol=0)
    # Monocular depth/pose gauge: initialize depth near truth and fix pose 0.
    poses=SE3.Identity(2).data
    ba(poses,disp,K,disp*0,target,torch.ones_like(target),disp[:1]*.1,ii,jj,1,2,8,.0001,1e-5,False)
    assert abs(float(poses[1,0])-.05)<.003 and torch.isfinite(disp).all(), poses
    print("SE(3), correlation channels, reprojection and both BA modes passed")


if __name__=="__main__":
    main()
