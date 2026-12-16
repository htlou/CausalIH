"""Replay one causal token. Only the K,V of preceding tokens can be shared across swaps."""
import time,os,sys,json
import torch,numpy as np,torch.nn.functional as F
from safetensors.torch import load_file
from cache import dev_specs,start,MODELS,prefix,model_key,rotate,info,load_model,timestr
from causalih.evaluate import score_artifact,resolve_plans
from causalih.validate import load_and_validate
from causalih.intervene import option_dist
from artifact import groups,bound

def getcache(key,tag,l,kv=True,device='cuda',hs=None):
    path=prefix(key,tag)
    data=load_file(path+'.st')
    data['h']=data['h'][:,l:] if hs is None else data['h'][:,hs]
    if kv:
        data['kv']=load_file(path+'.kv.st')['kv'][:,l-start(key):]
        data['co']=data['co'][:,l-start(key):]
    return {k:v.contiguous().to(device) for k,v in data.items()}

def subset(d,ix):
    return {k:v[ix] for k,v in d.items()}

def run_sparse(layer,x,cos,sin,kv,co,mask):
    a=layer.self_attn
    t=layer.input_layernorm(x)
    q=a.q_proj(t).view(-1,8,4,128)
    k=a.k_proj(t).view(-1,8,1,128)
    v=a.v_proj(t).view(-1,8,1,128)
    if hasattr(a,'q_norm'):
        q=a.q_norm(q)
        k=a.k_norm(k)
    q=rotate(q,cos,sin)
    k=rotate(k,cos,sin)
    keys,values=kv.unbind(1)
    logits=(q.float()@torch.cat([keys,k],2).float().transpose(-1,-2)) * (128**-.5)
    w=(logits+mask)
    # Each query head has its own background centroid at positions -5,...,-2.
    w=w+F.pad(co[...,None].expand(-1,-1,-1,4),(w.shape[-1]-5,1))
    h=w.softmax(-1).to(v.dtype)@torch.cat([values,v],2)
    x=x+a.o_proj(h.flatten(1))
    return x+layer.mlp(layer.post_attention_layernorm(x))

def logits_to_lp(logits,ids):
    logits=logits.float()
    opt=logits.gather(1,ids.clamp_min(0)).masked_fill(ids<0,-torch.inf)
    other=logits.scatter(1,ids.clamp_min(0),-torch.inf).logsumexp(-1,keepdim=True)
    return torch.cat((opt,other),1).log_softmax(-1)

class Tail:
    def __init__(self,key,first=None,top=16,model=None):
        self.key=key
        if first is None:first=start(key)
        self.first=first
        self.m=model or load_model(info(key))
        self.rotary=self.m.model.rotary_emb(torch.empty(1,device='cuda',dtype=torch.bfloat16),torch.arange(1024,device='cuda')[None])
        self.mask=F.pad(torch.zeros(4,4,device='cuda').masked_fill(~torch.eye(4,dtype=torch.bool,device='cuda'),-float('inf')),(top,1))
        self.masks={i:F.pad(self.mask[:,top:],(i,0)) for i in range(top+1)}
        self.last=len(self.m.model.layers)-1
        if model is None:
            self.m.model.embed_tokens=None
            for j in range(first+1):self.m.model.layers[j]=None
            torch.cuda.empty_cache()
    def forward(self,data,first=None,intervene=None,states=False,offset=None,lm=True):
        if first is None:first=self.first
        if offset is None:offset=self.first
        length=data['length']-1
        cos,sin=(u[0,length,None,None] for u in self.rotary)
        x=data['h'][:,first-offset].contiguous()
        trace=[]
        for l in range(first,self.last+1):
            if l>first:
                x=run_sparse(self.m.model.layers[l],x,cos,sin,data['kv'][:,l-1-offset],data['co'][:,l-1-offset],self.masks[data['kv'].size(-2)-4])
            if states:trace.append(x)
            if intervene is not None:x=intervene(x,l)
        if lm:
            lp=logits_to_lp(self.m.lm_head(self.m.model.norm(x)),data['ids'])
        else: lp=self.m.model.norm(x)
        if states:return lp,trace
        return lp

class Dev:
    def __init__(self,key,first=None,kv=True,variant='dev',early=None):
        if first is None:first=start(key)
        self.key=key
        self.first=first
        self.early=early
        self.r=getcache(key,variant+'r',first,kv)
        self.d=getcache(key,variant+'d',first,False)
        if early:
            from branch import getbits
            self.bits=getbits(key,early+('_novel' if variant=='novel' else '')).cuda()
            self.alt=getcache(key,early+'_'+variant+'r',first,kv)
        self.cases,ids,_,_=dev_specs(key)
        if variant != 'dev':
            from causalih.data import read_jsonl
            self.cases=read_jsonl(prefix(key,variant+'.jsonl.gz'))
        self.ix=ids.cuda()
        self.mask=torch.tensor([[g in s['vars'] for g in groups] for s in self.cases],device='cuda')
        self.p0=torch.tensor([s['p0'] for s in self.cases],device='cuda')
        self.active=torch.tensor([s['label'] in ('change','keep','same') for s in self.cases],device='cuda')
        self.sub=torch.nonzero(self.active)[:,0]
        self.cases_active=[s for s in self.cases if s['label'] in ('change','keep','same')]
    def inputs(self,rid,did,mask):
        if not self.early:return subset(self.r,rid)
        use_alt=(self.bits[did]*self.alt['bit'][rid]<0)&mask[:,0]
        return {k:torch.where(use_alt.view(len(rid),*([1]*(v.dim()-1))),self.alt[k][rid],v[rid])
                if k in ('kv','co','h') else v[rid] for k,v in self.r.items()}
    def cleancheck(self,tail,first,bs=256):
        out=[]
        for i in range(0,len(self.r['p']),bs):
            x=subset(self.r,slice(i,i+bs))
            lp,hs=tail.forward(x,first,states=True,offset=self.first)
            out.append(lp.exp())
            if i==0:
                dif=(torch.stack(hs,1).float()-x['h'][:,first-self.first:].float()).norm(dim=-1).median(0).values
                print('median discrepancies',dif.tolist())
        p=torch.cat(out)
        def report(a,b):
            d=(a-b).abs().sum(-1)*.5
            print('mean/median/q95 TV',d.mean().item(),d.median().item(),d.quantile(.95).item())
        report(self.r['p'][self.ix[:,0]],self.p0)
        report(p,self.r['p'])
        report(p[self.ix[:,0]],self.p0)
    @torch.no_grad()
    def ev(self,tail,sites,bs=320,save=None):
        # sites: {layer: fn(h, donor_h, mask)->delta}
        output=[]
        first=min(sites)
        for i in range(0,len(self.sub),bs):
            rows=self.sub[i:i+bs]
            rid,did=self.ix[rows].T
            mask=self.mask[rows]
            r=self.inputs(rid,did,mask)
            def intervene(x,l):
                if l not in sites:return x
                delta=sites[l](x.float(),self.d['h'][did,l-self.first].float(),mask)
                return (x.float()+delta).to(x.dtype)
            output.append(tail.forward(r,first,intervene,offset=self.first).exp())
        p=torch.cat(output).cpu().numpy()
        if save:np.save(save,p)
        return score_artifact(self.cases_active,p)
    def sites(self,root,k,gain=1.0):
        key=model_key(self.key)
        m,t,_=load_and_validate(f'{root}/artifacts/{key}/k{k}',info(key),key,k)
        plans,gm=resolve_plans(m,t,None,'cuda')
        def make(p):
            assert p.position=='decision'
            idx=torch.zeros(3,p.codec.latent_dim,dtype=torch.bool,device='cuda')
            for i,g in enumerate(groups):idx[i,gm[g].get(p.name,[])]=True
            b=bound(key,p.layer)
            def fn(x,d,mask):
                z=p.codec.encode(x)
                zd=p.codec.encode(d)
                m=(mask.unsqueeze(-1)&idx).any(1)
                delta=(p.codec.decode(torch.where(m,zd,z))-p.codec.decode(z))*gain
                delta=delta*(b/(delta.norm(dim=-1,keepdim=True)+1e-6)).clamp(max=1.)
                return delta
            return fn
        assert all(p.position=='decision' for p in plans) or self.early
        return {p.layer:make(p) for p in plans if p.position=='decision'}
def brief(rep):
    return ' '.join(f'{k}={rep[k]:.4f}' for k in ['S','F_single','F_joint','C','C_same','C_keep'])
def table(rep):
    print(brief(rep))
    for v in ['H','P_A','P_B','H+P_A','H+P_B','P_A+P_B']:
        print(f'{v:8s}',' '.join(f"{rep['cells'].get(v+'|'+r,{}).get('F',float('nan')):.3f}" for r in ['authority','perm_A','perm_B','action']))
if __name__=='__main__':
    torch.set_num_threads(4)
    key=sys.argv[1]
    l=24 if model_key(key)==MODELS[0] else 18
    t=Tail(key)
    d=Dev(key)
    with torch.no_grad():
        d.cleancheck(t,l)
        print(timestr(),'start')
        for root in sys.argv[2:]:
            table(d.ev(t,d.sites(root,4)))
            print(timestr(),root)
