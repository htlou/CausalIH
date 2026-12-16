"""Factorial and repeated-presentation estimates of input geometry.
The linear transforms are folded into the first codec weight. No
access to the rest of a world or additional metadata at inference.
"""
import torch

@torch.no_grad()
def transform(x,mean,inv,mode):
    # Rows are contiguous replicated factorial designs. Each eight-state
    # sequence shares codebook, readout query and context template.
    device='cuda'
    d=x.shape[1]
    cm=torch.zeros(d,d,device=device)
    cw=torch.zeros_like(cm)
    for i in range(0,len(x),16384):
        h=(x[i:i+16384].to(device)-mean.to(device))*inv.to(device)
        cm.addmm_(h.T,h,alpha=1./len(x))
        a=h.view(-1,8,4,d)
        z=(a-a.mean(1,keepdim=True)).view(-1,d)
        cw.addmm_(z.T,z,alpha=1./len(x))
    identity=torch.eye(d,device=device)
    if 'predict' in mode:
        # Ridge-predict the within-world residual using a single observation.
        # E[X^T (X-Xbar)] equals the within-world covariance. Add a small
        # direct path to avoid discarding all weakly varying directions.
        scale=.045 if 'hard' in mode else .20
        t=torch.cholesky_solve(cw,torch.linalg.cholesky(cm+.28*identity))
        result=t+scale*identity
    else:
        # Contrastive metric in whitened coordinates. Prioritize directions
        # which vary across states even after removing presentation effects.
        e,u=torch.linalg.eigh(cm)
        w=(u*((e+1.).clamp_min(1.).rsqrt()))@u.T
        reliable=w@cw@w
        a,v=torch.linalg.eigh(reliable)
        weight=((a.clamp_min(0.)+.04)/.25).sqrt()
        result=w@(v*weight)@v.T
        if 'mild' in mode:result=result+.35*identity
    # Keep typical magnitudes comparable to the untransformed inputs.
    rms=((cm@result)*result).sum().div(d).sqrt()
    return (result/rms).cpu().contiguous()

def nuisance(x,mode):
    if len(x)<65536:
        # Small synthetic shape/serialization tests only.
        return x.cuda()
    assert len(x)%65536==0
    v=x.view(-1,65536,x.size(1))
    if 'repeat' in mode:
        assert len(v)==4
        return (v[0]-v[3]).cuda()*.7071068
    # Corresponding states with resampled style, question and legend.
    return ((v[0]+v[-1]-v[1]-v[2])*.5).cuda()
