"""Within-world oracle activation patches, matched to the held-out H-only assay."""
from early import *
from causalih.evaluate import _batches
from branch import spec

@torch.no_grad()
def run(key,name,n=640):
    torch.set_num_threads(4)
    m=load_model(info(key))
    cache,render=data(key,make_builder(info(key)),['disc'])
    specs,p0,ps,_=sample(cache,n,False)
    specs=specs[:n]
    p0=p0[:n].float()
    ps=ps[:n].float()
    original=[render(t,i) for t,i in specs]
    target=[render(t,i^4) for t,i in specs]
    ma,ts=spec(key,name)
    bounds=json.load(open('/task/bounds/'+model_key(key)+'.json'))['bounds']
    plans,_=resolve_plans(ma,ts,bounds,'cuda')
    layers=[p.layer for p in plans]
    bylayer={p.layer:p for p in plans}
    locs=[(p.layer,POS) for p in plans]
    hstar={l:torch.empty(n,4096,device='cuda') for l in layers}
    for p in target:del p.input_ids[p.sites[POS]+1:]
    for ix in _batches(target,list(map(len,target)),15000,36):
        cap=capture(m,collate([target[q] for q in ix],0,'cuda'),locs)
        for l in layers:hstar[l][ix]=cap[l,POS]
    print(timestr(),'captured within-world H targets')
    names=['first','second','both','both_clipped','clean']
    out=torch.empty(n,len(names),4)
    for j,ix in enumerate(_batches(original,list(map(len,original)),3000,8)):
        b=collate([original[q] for q in ix],0,'cuda')
        k=len(ix)
        ar=torch.arange(k,device='cuda')
        req=b.sites[POS]
        x=m.model.embed_tokens(b.input_ids)
        pos=torch.arange(x.shape[1],device='cuda')[None]
        rope=m.model.rotary_emb(x,pos)
        for l,layer in enumerate(m.model.layers):
            x=layer(x,position_embeddings=rope,attention_mask=None,position_ids=pos,use_cache=False)
            if isinstance(x,tuple):x=x[0]
            if l==layers[0]:x=x.repeat(len(names),1,1)
            if l in layers:
                for i,mode in enumerate(names):
                    if mode=='clean':continue
                    if mode=='first' and l!=layers[0]:continue
                    if mode=='second' and l!=layers[1]:continue
                    y=hstar[l][ix]
                    if mode=='both_clipped':
                        old=x[i*k+ar,req].float()
                        d=y-old
                        y=old+d*(bylayer[l].bound/(d.norm(dim=-1,keepdim=True)+1.e-6)).clamp(max=1.)
                    x[i*k+ar,req]=y.to(x.dtype)
        last=b.last_idx.repeat(len(names))
        logits=m.lm_head(m.model.norm(x[torch.arange(len(x),device='cuda'),last]))
        out[ix]=logits_to_lp(logits,b.option_ids.repeat(len(names),1)).exp().view(len(names),k,4).transpose(0,1).cpu()
        if j%20==0:print(timestr(),j)
    stats={mode:fidelity(out[:,i],p0,ps) for i,mode in enumerate(names)}
    json.dump(stats,open(f'runs/pairedpatch_{key}_{name}.json','w'),indent=2)
    print(timestr(),stats)
if __name__=='__main__':run(*sys.argv[1:3])
