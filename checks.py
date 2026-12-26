"""Fast, data-independent regression checks for the shipped weights and samplers."""
from pathlib import Path
import torch
from diffusion import fold, unfold, schedule
from sample import load, generate

def main():
    torch.set_num_threads(2)
    torch.manual_seed(16)
    z=torch.randn(5,16,16,3)
    assert torch.equal(unfold(fold(z)),z)
    t=torch.rand(5)
    a,s=schedule(t)
    x=torch.rand_like(z)*2-1
    vt=a*z-s*x
    assert torch.allclose(a*(a*x+s*z)-s*vt,x,atol=1e-6)
    net=load(Path(__file__).parent/'results'/'model.pt')
    lab=torch.eye(5)
    p=generate(net,z,lab,10,1.5,seed=0)
    q=generate(net,z,lab,10,1.5,seed=500)
    assert torch.equal(p,q)
    assert not torch.allclose(p,generate(net,z,lab.roll(1,0),10,1.5))
    assert torch.equal(generate(net,z,lab,10,0),generate(net,z,lab.roll(1,0),10,0))
    a=generate(net,z,lab,100,1.5,'ddpm',seed=0)
    b=generate(net,z,lab,100,1.5,'ddpm',seed=1)
    assert not torch.allclose(a,b)
    for output in (a,b,p):
        assert output.shape==z.shape and output.isfinite().all() and output.abs().max()<=1
    print("All checks passed.")
if __name__=='__main__':
    main()
