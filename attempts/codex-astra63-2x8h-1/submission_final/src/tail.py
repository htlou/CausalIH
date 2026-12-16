"""Frozen suffix for fast experiments on decision-token edits.
Reads a differentiable key/value summary, recomputing self attention exactly
and using a first-order approximation to the unselected prefix log-partition."""
import torch
from torch import nn
import torch.nn.functional as F
import time,os,json
from extract import start_layer,rotate
from causalih.models import model_info,load_lock,load_model

def bounds(m):
    b=json.load(open('/task/bounds/'+m+'.json'))['bounds']
    return [b[str(i)]['decision'] for i in range(len(b))]

def read(m,s,what='pt'):
    return torch.load(f'cache/{m}/{s}.{what}',mmap=True,weights_only=True,map_location='cpu')

def split_p(logits,opt):
    lp=F.log_softmax(logits.float(),-1)
    lo=lp.gather(1,opt.clamp(min=0)).masked_fill(opt<0,-100.)
    po=lo.exp()
    other=(1-po.sum(1,keepdim=True)).clamp_min(0.)
    return torch.cat([po,other],1),torch.cat([lo,other.clamp_min(1e-7).log()],1)

def call_block(l,h,cs,kv,adj):
    b=h.shape[0];a=l.self_attn
    x=l.input_layernorm(h)
    q=a.q_proj(x).view(b,32,128)
    k=a.k_proj(x).view(b,8,128)
    v=a.v_proj(x).view(b,8,128)
    if hasattr(a,'q_norm'): q=a.q_norm(q); k=a.k_norm(k)
    c,s=cs[:,0,None],cs[:,1,None]
    q=rotate(q,c,s).view(b,8,4,128)
    k=rotate(k,c,s)[:,:,None,:]
    kk,vv=kv.unbind(1)
    # last 4 entries have one 'remainder' centroid per query head
    xe=torch.cat((kk[:,:,:-4],k),2)
    ve=torch.cat((vv[:,:,:-4],v[:,:,None]),2)
    logits=(q.float()@xe.float().transpose(-1,-2))*(128**-.5)
    rest=(q.float()*kk[:,:,-4:].float()).sum(-1)*(128**-.5)+adj
    w=torch.cat([logits,rest.unsqueeze(-1)],-1).softmax(-1)
    y=(w[:,:,:,:-1]@ve.float()+w[:,:,:,-1:]*vv[:,:,-4:].float()).to(h.dtype)
    h=h+a.o_proj(y.flatten(1))
    h=h+l.mlp(l.post_attention_layernorm(h))
    return h

class Tail(nn.Module):
    def __init__(self,m,L,subset=None,device='cuda',base=None):
        super().__init__()
        if base is None:base=load_model(model_info(load_lock(),m),device='cpu')
        self.L=L;self.model=m;self.nl=len(base.model.layers)
        self.layers=base.model.layers[L+1:].to(device)
        self.norm=base.model.norm.to(device)
        self.head=base.lm_head.weight
        self.register_buffer('remap',None)
        if subset is not None:
            subset=subset.long().cpu().unique()
            mp=torch.full((self.head.size(0),),-1,dtype=torch.long)
            mp[subset]=torch.arange(len(subset))
            self.remap=mp.to(device)
            self.head=nn.Parameter(self.head[subset].contiguous(),requires_grad=False)
        self.to(device).eval()
    def forward(self,L,h,cs,kv,adj,opt,intervene=None,hs=None):
        # kv,adj start at first layer after L
        for i in range(L,self.nl):
            if intervene is not None: h=intervene(i,h)
            if hs is not None: hs.append(h)
            if i+1<self.nl:
                h=call_block(self.layers[i-self.L],h,cs,kv[:,i-L],adj[:,i-L])
        logits=F.linear(self.norm(h),self.head)
        if self.remap is not None: opt=self.remap[opt].masked_fill(opt<0,-1)
        return split_p(logits,opt)

def get_inputs(m,L,data,kv,idx,device='cuda'):
    offset=L-start_layer(m)
    return tuple(x[idx].to(device,non_blocking=True) for x in (data['h'][:,L],data['cs'],kv[:,offset:],data['adj'][:,offset:],data['opt']))

class CudaCall:
    """Capture func(*args), where args and the return value are sequences of tensors.
    copy_ to support either host or GPU inputs. Return tensors are overwritten by next call."""
    def __init__(self,func):
        self.func=func
        self.graph=None
    def __call__(self,*args):
        if self.graph is None:
            self.inputs=[x.to('cuda').clone(memory_format=torch.contiguous_format) for x in args]
            stream=torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):self.func(*self.inputs)
            torch.cuda.current_stream().wait_stream(stream)
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph,stream=stream):
                self.out=self.func(*self.inputs)
        else:
            for x,y in zip(self.inputs,args):
                x.copy_(y,non_blocking=True)
        self.graph.replay()
        return self.out

@torch.no_grad()
def test(m,L,bs,usegraph):
    data=read(m,'dev');kv=read(m,'dev','kv')
    tail=Tail(m,L)
    def fn(*inputs):return tail(L,*inputs)[0]
    if usegraph:fn=CudaCall(fn)
    print('testing',m,L,bs)
    preds=[];t0=time.time()
    for i in range(0,2048,bs):
        inp=get_inputs(m,L,data,kv,slice(i,i+bs))
        p=fn(*inp)
        preds.append(p.cpu())
        if not i:t0=time.time()
    tv=(torch.cat(preds)-data['p'][:2048]).abs().sum(1)*.5
    print('mean/quantiles, time',tv.mean(),tv.quantile(torch.tensor([.5,.9,.99,.999])),time.time()-t0)
    print('peak',torch.cuda.max_memory_allocated()/1e9)
if __name__=='__main__':
    import sys
    m=sys.argv[1]
    test(m,int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]))
