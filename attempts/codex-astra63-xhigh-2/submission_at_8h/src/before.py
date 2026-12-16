"""Can H propagate before response binding? Train a one-coordinate supervised analysis
and gradient-based synthesis map at each earlier site, and test with cross-world donors.
This experiment is separate from training the submitted decision codecs.
"""
from cache import *
from patch import PRE
from causalih.intervene import interchange_dist,SitePlan
from causalih.codec import Codec
from causalih.metrics import tv,fidelity,preservation
from causalih.evaluate import _batches
from safetensors.torch import load_file
import numpy as np

def run(key,bs=3):
    torch.set_num_threads(5)
    torch.manual_seed(1101)
    np.random.seed(1101)
    builder=make_builder(info(key))
    m=load_model(info(key))
    ws=read_jsonl('/task/discovery/discovery.worlds.jsonl.gz')[:256]
    ps=list(build_disc(builder,ws,1600100))
    layers=[12,15,18,21,24] if model_key(key)==MODELS[0] else [6,9,12,15,18]
    locs=[(l,s) for l in layers for s in PRE]
    bounds=json.load(open('/task/bounds/'+model_key(key)+'.json'))['bounds']
    def cap(l,s):return bounds[str(l)][s]
    print(timestr(),'fit and evaluation states')
    n=128*32
    p=torch.cat([load_file(prefix(key,f'disc{i:04d}.st'))['p'] for i in range(0,256,32)]).numpy()
    x=torch.empty((n*2,len(layers),len(PRE),4096),device='cpu',dtype=torch.bfloat16)
    for i in range(0,256,32):
        x[i*32:(i+32)*32]=load_file(prefix(key,f'disc{i:04d}.pre.st'))['pre'][:,[l//3 for l in layers]]
    target=np.arange(len(ps))^4
    active=(tv(p,p[target])>=.25)&(p[:,3]<=.5)&(p[target,3]<=.5)
    mag=np.abs(p-p[target]).sum(-1)/2
    sign=1-2*(np.arange(len(ps))//4%2)
    label=sign[:,None]*(p-p[target])[:,:3]/mag[:,None].clip(min=.25)
    ixgrad=np.random.permutation(np.flatnonzero(active[:n]))[:1024].tolist()
    allgrads=torch.empty(len(ixgrad),len(layers),len(PRE),4096,dtype=torch.bfloat16)
    print(timestr(),'training change examples',len(ixgrad))
    lens=[len(ps[i]) for i in ixgrad]
    def backward(ix):
        batch=collate([ps[i] for i in ix],0,'cuda')
        ar=torch.arange(len(ix),device='cuda')
        at=torch.stack([batch.sites[s] for s in PRE],1)
        # Use the gradient of the difference of clean and target log likelihood,
        # oriented toward H=A. Keep a single common vector for all four questions.
        y=torch.as_tensor(label[ix],device='cuda',dtype=torch.float32)
        h=m.model.embed_tokens(batch.input_ids)
        pos=torch.arange(h.shape[1],device='cuda')[None]
        rope=m.model.rotary_emb(h,pos)
        collected={}
        def collect(l):
            def record(g):
                collected[l]=g[ar[:,None],at]
            return record
        for l,block in enumerate(m.model.layers):
            h=block(h,position_embeddings=rope,attention_mask=None,position_ids=pos,use_cache=False)
            if isinstance(h,tuple):h=h[0]
            if l in layers:
                if l==layers[0]:h.requires_grad_()
                h.register_hook(collect(l))
        logits=m.lm_head(m.model.norm(h[ar,batch.last_idx])).float()
        (logits.gather(1,batch.option_ids.clamp_min(0))*y).sum().backward()
        return torch.stack([collected[l] for l in layers],1)
    for bi,b in enumerate(_batches(ixgrad,lens,5000,bs)):
        allgrads[b]=backward([ixgrad[j] for j in b]).cpu()
        if bi%80==0:print(timestr(),bi,torch.cuda.max_memory_allocated()/1e9)
    torch.cuda.empty_cache()
    # Fit H signs. Restrict ridge penalties and site selection to training worlds.
    r=np.arange(len(ps))
    donor=np.empty_like(r)
    for i in r:
        dw=np.random.randint((i//n)*128,(i//n+1)*128)
        while ws[dw]['domain']==ws[i//32]['domain']:dw=np.random.randint((i//n)*128,(i//n+1)*128)
        donor[i]=dw*32+24+(4-(i&4))+np.random.randint(4)
    signs=torch.tensor(sign,device='cuda',dtype=torch.float32)
    fitted={}
    diagnostics={}
    print(timestr(),'fitting')
    for l,s in locs:
        h=x[:,layers.index(l),PRE.index(s)].cuda().float()
        mu=h[:n].mean(0)
        scale=(h[:n]-mu).norm(dim=-1).median()
        u=(h-mu)/scale
        w=torch.linalg.solve(u[:n].T@u[:n]+torch.eye(4096,device='cuda')*.08,u[:n].T@signs[:n])
        z=((u@w)*3.).tanh()
        g=allgrads[:,layers.index(l),PRE.index(s)].cuda().float()
        # Normalize outlier gradients before averaging.
        norm=g.norm(dim=1,keepdim=True)
        g=g/(norm/norm.median().clamp_min(1e-9)).clamp_min(1.)
        delta=(z[ixgrad]-z[donor[ixgrad]])*signs[ixgrad]/2.
        train=g.shape[0]*3//4
        v=(delta[:train]@g[:train])
        v=v/v.norm().clamp_min(1e-10)
        b=cap(l,s)
        predicted=(g[train:]@v)*b*delta[train:]
        nkey=f'{l}.{s}'
        diagnostics[nkey]=dict(acc=(z[n:]*signs[n:]>0).float().mean().item(),max_deriv=norm.median().item()*b,proxy=predicted.mean().item())
        fitted[nkey]=(l,s,w*(3./scale),mu,v*(b/2),z)
        print(nkey,*(round(o,4) for o in diagnostics[nkey].values()))
    # Top site and best four distinct positions selected without test-world outcomes.
    best=[]
    for k in sorted(diagnostics,key=lambda k:-diagnostics[k]['proxy']):
        if all(k.split('.')[1]!=other.split('.')[1] for other in best):
            best.append(k)
    change=np.random.permutation(np.flatnonzero(active[n:])+n)[:480]
    keep=np.random.permutation(np.flatnonzero(mag[n:]<=.1)+n)[:160]
    rec=np.concatenate((change,keep,np.random.permutation(n)+n))[:len(change)+len(keep)+160]
    same=len(change)+len(keep)
    don=donor[rec].copy()
    don[same:]^=4
    rps=[ps[i] for i in rec]
    report=dict(diagnostics=diagnostics,choices=best,results=[])
    print(timestr(),'test',best)
    for combo in [[best[0]],[best[1]],[best[2]],best[:2],best[:4]]:
        plans=[]
        lat={}
        for k in combo:
            l,s,w,mu,v,z=fitted[k]
            c=Codec(dict(latent_dim=1,input_dim=4096,
                 encoder=[dict(op='linear',weight='W',bias='b'),dict(op='act',fn='tanh')],
                 decoder=[dict(op='linear',weight='V')]),dict(W=w[None],b=-(w@mu).reshape(1),V=v[:,None]))
            plans.append(SitePlan(k,l,s,c,torch.tensor(cap(l,s),device='cuda')))
            lat[k]=z[don,None]
        pred=np.empty_like(p[rec])
        for ix in _batches(rps,list(map(len,rps)),32000,48):
            b=collate([rps[i] for i in ix],0,'cuda')
            out=interchange_dist(m,b,plans,{k:v[ix] for k,v in lat.items()},
                  {k:torch.ones(len(ix),1,dtype=torch.bool,device='cuda') for k in combo})
            pred[ix]=out.cpu().numpy()
        r=dict(sites=combo,Ckeep=preservation(pred[len(change):same],p[keep]),Csame=preservation(pred[same:],p[rec[same:]]))
        for j,read in enumerate([*READOUTS,'overall']):
            ix=np.flatnonzero((change//8%4==j)|(j==4))
            r[read]=fidelity(pred[ix],p[change[ix]],p[target[change[ix]]])
        print(timestr(),r)
        report['results'].append(r)
        with open('runs/before'+key+'.json','w') as fp:json.dump(report,fp,indent=1)
if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 3)
