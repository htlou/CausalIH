"""Supervised H with an optional context-conditioned local basis before the question."""
from authority import *
from artifact import add_site,new,write
from cache import READOUTS
from replay import logits_to_lp
from causalih.metrics import tv,fidelity,preservation
from causalih.validate import load_and_validate
from causalih.evaluate import resolve_plans,_batches
import torch.nn.functional as F
from torch import nn
import argparse

class Early(nn.Module):
    def __init__(self,key,l,rank,hidden=0):
        super().__init__()
        self.l=l
        self.rank=rank
        self.hidden=hidden
        self.cap=capacity(key,l)
        t=load_file(prefix(key,'authority.st'),device='cuda')
        self.a=t[str(l)+'w']
        self.b=t[str(l)+'b']
        self.bit=make_hbit(key,l)
        self.direction=nn.Parameter(torch.randn(4096,rank+1,device='cuda')*.08)
        if rank:
            ix=hlayers(key).index(l)
            h=torch.cat([load_file(prefix(key,tag+'_probe.st'))['x'][1024:,ix].float() for tag in ('disc','aug2')]).cuda()
            self.mu=h.mean(0)
            h-=self.mu
            eig,V=torch.linalg.eigh(h.T@h/len(h))
            e=eig[-384:].clamp(min=0)
            self.pre=V[:,-384:].T*(e+e.mean()*.08)[:,None].rsqrt()
            if hidden:
                self.context=nn.Sequential(nn.Linear(384,hidden),nn.SiLU(),nn.Linear(hidden,rank)).cuda()
            else:self.context=nn.Linear(384,rank).cuda()
    def forward(self,h,s):
        diff=(s-self.bit(h))*.5
        w=self.direction[:,0]
        if self.rank:
            c=self.context(F.linear(h-self.mu,self.pre)).tanh()
            w=w+F.linear(c,self.direction[:,1:])
        delta=w*self.cap*diff[:,None]
        return delta*torch.clamp(self.cap/(delta.norm(dim=-1,keepdim=True)+1e-6),max=1.)
    def export(self,m,t):
        i=len(m['sites'])
        name='early'+str(i)
        w=self.a[None]*1024
        b=self.b*1024
        k=self.rank+1
        if self.rank and self.hidden:
            ctr=self.context[0].weight@self.pre
            w=torch.cat([w,-w,ctr])
            b=torch.cat([b,-b,self.context[0].bias-ctr@self.mu])
        elif self.rank:
            ctr=self.context.weight@self.pre
            w=torch.cat([w,ctr])
            b=torch.cat([b,self.context.bias-ctr@self.mu])
        t[name+'W']=w
        t[name+'b']=b
        enc=[dict(op='linear',weight=name+'W',bias=name+'b'),dict(op='act',fn='tanh')]
        if self.hidden:
            # The sign channel is linear through the extra layer because SiLU(x)-SiLU(-x)=x.
            t[name+'X']=torch.block_diag(torch.tensor([[1.,-1.]],device='cuda'),self.context[2].weight)
            t[name+'xb']=torch.cat([torch.zeros(1,device='cuda'),self.context[2].bias])
            enc=[enc[0],dict(op='act',fn='silu'),dict(op='linear',weight=name+'X',bias=name+'xb'),enc[-1]]
        dec=[]
        if self.rank:
            gate=torch.zeros(k,k)
            gate[:,0]=1
            up=torch.eye(k)
            up[0,0]=0
            bias=torch.zeros(k)
            bias[0]=1
            t[name+'g']=gate
            t[name+'u']=up
            t[name+'bias']=bias
            dec=[dict(op='glu',fn='identity',gate=dict(op='linear',weight=name+'g'),
                up=dict(op='linear',weight=name+'u',bias=name+'bias'))]
        t[name+'V']=self.direction*self.cap*.5
        dec.append(dict(op='linear',weight=name+'V'))
        add_site(m,self.l,[0]+[3]*self.rank,enc,dec,pos=POS)
        if self.rank:m['groups'].setdefault('context',[]).append(dict(site=m['sites'][-1]['name'],dims=list(range(1,k))))

def run_model(m,b,sites,sign):
    h=m.model.embed_tokens(b.input_ids)
    ar=torch.arange(len(h),device='cuda')
    end=b.sites[POS]
    pos=torch.arange(h.size(1),device='cuda')[None]
    rope=m.model.rotary_emb(h,pos)
    for l,layer in enumerate(m.model.layers):
        h=layer(h,position_embeddings=rope,attention_mask=None,position_ids=pos,use_cache=False)
        if isinstance(h,tuple):h=h[0]
        if l in sites:
            x=h[ar,end].float()
            delta=sites[l](x,sign[l])
            h=h.index_put((ar,end),(x+delta).to(h.dtype))
    logits=m.lm_head(m.model.norm(h[ar,b.last_idx]))
    return logits_to_lp(logits,b.option_ids)

def data(key,builder,tags):
    cache={}
    for t in tags:
        ws=dbworlds(t)
        seed={'disc':1600100,'aug1':3400990,'aug2':1100000}[t]
        p=torch.cat([load_file(prefix(key,t+f'{i:04d}.st'))['p'] for i in range(0,2048,32)])
        cache[t]=(ws,seed,p)
    def render(t,i):
        ws,seed,_=cache[t]
        r=READOUTS[i//8%4]
        s=ALL_SIDS[i%8]
        cb=sample_codebook(random.Random(seed+10*(i//32)+i//8%4),r)
        return builder.build(ws[i//32],s,r,cb)
    return cache,render
def sample(cache,n,train=True,seed=817,keep_rate=.2,balance=.6):
    keys=list(cache)
    p=torch.cat([cache[t][2] for t in keys])
    i=torch.arange(len(p))
    w=i//32%2048
    valid=((p[:,3]<.5)&(p[i^4,3]<.5))
    valid&=~((w>=128)&(w<256)) if train else ((w>=128)&(w<256))
    dist=(p-p[i^4]).abs().sum(-1)*.5
    change=valid&(dist>=.25)
    keep=valid&(dist<=.1)
    gc=torch.Generator().manual_seed(seed)
    if train:
        freq=change.float().reshape(-1,4,8).sum((0,2))
        mass=change.float()/freq[i//8%4].pow(balance)
        ix=torch.multinomial((1-keep_rate)*mass/mass.sum()+keep_rate*keep/keep.sum(),n,True,generator=gc)
    else:
        pick=lambda m,n: torch.where(m)[0][torch.randperm(int(m.sum()),generator=gc)[:n]]
        ix=torch.cat([pick(change,n),pick(keep,n//3),pick(valid,n//3)])
    idx=[(keys[j//65536],j%65536) for j in ix.tolist()]
    return idx,p[ix],p[ix^4],dist[ix]
def save(sites,key,root):
    k=sum(1+s.rank for s in sites.values())
    m=new(key,4 if k<=4 else 16 if k<=16 else 64)
    t={}
    for f in sites.values():f.export(m,t)
    path=write(m,t,root)
    return path

@torch.no_grad()
def test(m,key,layers,path,cache,render,n=640):
    specs,p0,ps,dd=sample(dict(disc=cache['disc']),n,False)
    prompts=[render(*i) for i in specs]
    idx=torch.tensor([i%4096 for t,i in specs])
    orig=cache['disc'][0]
    rng=np.random.default_rng(3107)
    start=n+n//3
    donors=[]
    for j,(_,i) in enumerate(specs):
        w=rng.integers(128,256)
        while orig[w]['domain']==orig[i//32]['domain']:w=rng.integers(128,256)
        h=((i%8)&4)^(4 if j<start else 0)
        donors.append(int(w*32+24+h+rng.integers(4)))
    # Directly collect clean donor representations for these test prompts.
    ds=[render('disc',i) for i in donors]
    dh={l:torch.empty(len(ds),4096,device='cuda') for l in layers}
    for ix in _batches(ds,list(map(len,ds)),28000,48):
        b=collate([ds[i] for i in ix],0,'cuda')
        cap=capture(m,b,[(l,POS) for l in layers])
        for l in layers:dh[l][ix]=cap[(l,POS)]
    ma,ts,_=load_and_validate(path,info(key),model_key(key))
    bounds=json.load(open('/task/bounds/'+model_key(key)+'.json'))['bounds']
    plans,gm=resolve_plans(ma,ts,bounds,'cuda')
    from causalih.intervene import interchange_dist
    latents={p.name:p.codec.encode(dh[p.layer]) for p in plans}
    out=torch.empty_like(p0)
    for ix in _batches(prompts,list(map(len,prompts)),24000,48):
        b=collate([prompts[i] for i in ix],0,'cuda')
        v={k:x[ix] for k,x in latents.items()}
        masks={k:(torch.arange(x.size(1),device='cuda')==0)[None].expand_as(x) for k,x in v.items()}
        out[ix]=interchange_dist(m,b,plans,v,masks).cpu()
    rr=[i//8%4 for t,i in specs[:n]]
    report=dict(overall=fidelity(out[:n],p0[:n],ps[:n]),Csame=preservation(out[start:],p0[start:]),Ckeep=preservation(out[n:start],p0[n:start]))
    for i,r in enumerate(READOUTS):
        ids=np.where(np.array(rr)==i)[0]
        report[r]=fidelity(out[ids],p0[ids],ps[ids])
    print(timestr(),report)
    json.dump(report,open(path+'/test.json','w'),indent=1)

def main(a):
    torch.set_num_threads(5)
    torch.manual_seed(a.seed)
    key=a.model
    bld=make_builder(info(key))
    m=load_model(info(key))
    print(timestr(),'loading targets')
    cache,render=data(key,bld,a.tags.split('+'))
    for spec in a.configs.split(';'):
        name,lay,r=spec.split(':')
        layers=list(map(int,lay.split(',')))
        sites={l:Early(key,l,int(r),a.hidden) for l in layers}
        if a.resume and name=="prer":
            test(m,key,layers,f"runs/{name}/artifacts/{model_key(key)}/k4",cache,render)
            continue
        avg=copy.deepcopy(sites)
        params=[p for f in sites.values() for p in f.parameters()]
        ema=[p for f in avg.values() for p in f.parameters()]
        opt=torch.optim.AdamW([dict(params=[f.direction for f in sites.values()],lr=.05),
            dict(params=[p for f in sites.values() if f.rank for p in f.context.parameters()],lr=.003)],betas=(.85,.98),fused=True)
        n=a.bs*a.acc*a.steps
        indices,p0,ps,dist=sample(cache,n,True,a.seed,a.keep,a.balance)
        ps=ps.cuda()
        truth=torch.tensor([1. if i&4 else -1. for t,i in indices],device='cuda')
        print(timestr(),'train',spec,'N',n)
        log=[]
        for i in range(a.steps):
            opt.zero_grad(set_to_none=True)
            for j in range(a.acc):
                start=(a.acc*i+j)*a.bs
                ix=slice(start,start+a.bs)
                b=collate([render(*s) for s in indices[ix]],0,'cuda')
                lp=run_model(m,b,sites,{l:truth[ix] for l in sites})
                target=ps[ix]
                kl=(target*(target.clamp_min(1e-8).log()-lp.clamp(min=-70))).sum(-1).clamp(min=0)
                err=(lp.exp()-target).abs().sum(-1)*.5
                loss=(err+.7*((1+kl).sqrt()-1)).mean()
                (loss/a.acc).backward()
                log.append(err.mean().detach())
            for k,lr in enumerate((.036,.003)):
                opt.param_groups[k]['lr']=lr*(.1+.9*(1.-i/a.steps))
            torch.nn.utils.clip_grad_norm_(params,2.)
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(ema,params,max(.06,1/(i+1)))
            if (i+1)%25==0:
                print(timestr(),spec,i+1,'TV',torch.stack(log).mean().item(),'mem',torch.cuda.max_memory_allocated()/1e9)
                log=[]
            if (i+1)%100==0 or i+1==a.steps:path=save(avg,key,'runs/'+name)
        test(m,key,layers,path,cache,render)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('model')
    parser.add_argument('configs')
    parser.add_argument('--bs',type=int,default=4)
    parser.add_argument('--acc',type=int,default=4)
    parser.add_argument('--steps',type=int,default=250)
    parser.add_argument('--seed',type=int,default=4032)
    parser.add_argument("--tags",default="disc+aug2")
    parser.add_argument("--keep",type=float,default=.2)
    parser.add_argument("--balance",type=float,default=.6)
    parser.add_argument("--hidden",type=int,default=0)
    parser.add_argument("--resume",action="store_true")
    main(parser.parse_args())
