"""Reduce the training attention cache further for runs with two trajectories and many variants.
Merge low-mass keys with each head's background, correcting its log mass at the clean query.
"""
import torch
import torch.nn.functional as F
from cache import rotate

@torch.no_grad()
def reduce_cache(d,tail,keep):
    b,len_tail,_,g,m,w=d['kv'].shape
    n=m-4
    assert 0<keep<n
    cos,sin=(x[0,d['length']-1,None,None] for x in tail.rotary)
    out=d['kv'].new_empty(b,len_tail,2,g,keep+4,w)
    for j in range(len_tail):
        layer=tail.m.model.layers[tail.first+j+1]
        a=layer.self_attn
        q=a.q_proj(layer.input_layernorm(d['h'][:,j].contiguous())).view(b,g,4,w)
        if hasattr(a,'q_norm'):q=a.q_norm(q)
        q=rotate(q,cos,sin).float()
        k,v=d['kv'][:,j].unbind(1)
        logits=(q@k[:,:,:n].float().transpose(2,3))*(w**-.5)
        rest=(q*k[:,:,n:].float()).sum(-1)*(w**-.5)+d['co'][:,j]
        score=torch.cat((logits,rest[...,None]),-1)
        rank=score.softmax(-1)[...,:n].amax(2)
        ix=rank.topk(keep,-1,sorted=False).indices
        score.scatter_(3,ix.unsqueeze(2).expand(-1,-1,4,-1),-torch.inf)
        attention=score.softmax(-1)
        gather=ix[...,None].expand(-1,-1,-1,w)
        def merge(x):
            return attention[...,:n]@x[:,:,:n].float()+attention[...,n:]*x[:,:,n:].float()
        km,vm=merge(k),merge(v)
        d['co'][:,j]=score.logsumexp(-1)-(q*km).sum(-1)*(w**-.5)
        out[:,j,0,:,:keep]=k.gather(2,gather)
        out[:,j,1,:,:keep]=v.gather(2,gather)
        out[:,j,0,:,keep:]=km
        out[:,j,1,:,keep:]=vm
    d['kv']=out
    return d
if __name__=='__main__':
    import sys,copy
    from replay import Dev,Tail,brief
    key,k=sys.argv[1:3]
    first=22 if key=='0' else 15
    torch.set_num_threads(4)
    tail=Tail(key,first)
    dev=Dev(key,first)
    sites=dev.sites('runs/mixg',16)
    print(brief(dev.ev(tail,sites)))
    reduce_cache(dev.r,tail,int(k))
    print(brief(dev.ev(tail,sites)))
    dev.r['kv']=dev.r['kv'].to(torch.float8_e4m3fn).bfloat16()
    print(brief(dev.ev(tail,sites)))
