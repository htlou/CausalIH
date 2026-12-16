"""Optional signed-variable initialization on multiple discovery presentations.

Pair action-heavy samples across two renderings of the same state. The
downstream interchange and matched control objective is run afterwards.
"""
import time,math,torch
import torch.nn.functional as F
from probe import states

def initialize(f,x,steps,lr=.0007,vlr=.004,tie=.15,batch=768):
    assert len(x)%65536==0 and f.group[:3].tolist()==[0,1,2] and f.hid
    first=[f.W]
    post=[f.V,f.b]
    others=[p for key,p in f.named_parameters() if key in ('U','R','ingate','inup','down')]
    opt=torch.optim.AdamW([dict(params=first,lr=lr),dict(params=post,lr=vlr),dict(params=others,lr=vlr*.4)],
        weight_decay=.08,betas=(.9,.98),fused=True)
    init=[g['lr'] for g in opt.param_groups]
    views=len(x)//65536
    X=x.contiguous().cuda()
    table=states().cuda()
    dt=time.time()
    f.drop=.04
    for j in range(steps):
        scale=min((j+5)/20,.2+.8*math.cos(math.pi*.5*j/steps)**2)
        for g,e in zip(opt.param_groups,init):g['lr']=scale*e
        opt.zero_grad(set_to_none=True)
        # Random state and readout, half the time force action.
        v=torch.randint(views,(batch,),device='cuda')
        z=torch.randint(16384,(batch,),device='cuda')
        q=torch.randint(8,(batch,),device='cuda').clamp_max_(3)
        t=z*4+q
        u=(v+torch.randint(1,views,(batch,),device='cuda'))%views
        ids=torch.cat([t+v*65536,t+u*65536])
        f.encode(X[ids].float())
        logits=f.logits[:,:3]
        a=logits*table[z%8].repeat(2,1)
        loss=(F.softplus(-2*a)+.026*a).mean()
        ab,cd=torch.tanh(logits).chunk(2)
        loss=loss+tie*(ab-cd).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(f.parameters(),.35)
        opt.step()
        if (j+1)%500==0 or j==steps-1:
            print(time.ctime(),'warm',j+1,'sec',round(time.time()-dt,1),'loss',round(float(loss.detach()),4),
                'accuracy',*[round(s,4) for s in (a.detach()>0).float().mean(0).tolist()])
    f.drop=0.
    f.zero_grad(set_to_none=True)
    f.logits=None
