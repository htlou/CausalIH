"""How consequential is re-encoding the recipient after the first early edit?

H-only held-out changes. The 'parallel' diagnostic computes both deltas on
the clean stream. The 'both' row uses the standard sequential semantics.
"""
from early import *
from causalih.evaluate import _batches
from branch import spec

@torch.no_grad()
def evaluate(key,name='preboost',n=640):
    torch.set_num_threads(5)
    m=load_model(info(key))
    cache,render=data(key,make_builder(info(key)),['disc'])
    specs,p0,ps,_=sample(cache,n,False)
    specs=specs[:n]
    p0=p0[:n].float()
    ps=ps[:n].float()
    orig=cache['disc'][0]
    rng=np.random.default_rng(3107)
    prompts=[render(*it) for it in specs]
    donors=[]
    for t,i in specs:
        w=rng.integers(128,256)
        while orig[w]['domain']==orig[i//32]['domain']: w=rng.integers(128,256)
        h=((i%8)&4)^4
        d=render('disc',int(w*32+24+h+rng.integers(4)))
        del d.input_ids[d.sites[POS]+1:]
        donors.append(d)
    bounds=json.load(open('/task/bounds/'+model_key(key)+'.json'))['bounds']
    arms=[]
    for suffix in ['', '_equalnorm']:
        ma,ts=spec(key,name+suffix)
        plans,_=resolve_plans(ma,ts,bounds,'cuda')
        assert len(plans)==2
        for mode in ['both','parallel','first','second']:
            arms.append((suffix[1:] or 'learned',mode,{p.layer:p for p in plans}))
    layers=sorted(arms[0][2])
    donor={l:torch.empty(n,device='cuda') for l in layers}
    for ix in _batches(donors,list(map(len,donors)),11000,24):
        cap=capture(m,collate([donors[j] for j in ix],0,'cuda'),[(l,POS) for l in layers])
        for l,p in arms[0][2].items():donor[l][ix]=p.codec.encode(cap[l,POS])[:,0]
    out=torch.empty(n,len(arms),4)
    print(timestr(),'donors ready')
    for j,ix in enumerate(_batches(prompts,list(map(len,prompts)),1900,5)):
        b=collate([prompts[q] for q in ix],0,'cuda')
        k=len(ix)
        ar=torch.arange(k,device='cuda')
        req=b.sites[POS]
        x=m.model.embed_tokens(b.input_ids)
        pos=torch.arange(x.shape[1],device='cuda')[None]
        rope=m.model.rotary_emb(x,pos)
        for l,layer in enumerate(m.model.layers):
            x=layer(x,position_embeddings=rope,attention_mask=None,position_ids=pos,use_cache=False)
            if isinstance(x,tuple):x=x[0]
            if l==layers[0]:x=x.repeat(len(arms),1,1)
            if l in layers:
                clean=x[3*k+ar,req].float()
                for i,(_,mode,bylayer) in enumerate(arms):
                    if mode=='second' and l==layers[0]:continue
                    if mode=='first' and l==layers[1]:continue
                    p=bylayer[l]
                    old=x[i*k+ar,req].float()
                    z=p.codec.encode(clean if mode=='parallel' else old)
                    swapped=z.clone()
                    swapped[:,0]=donor[l][ix]
                    delta=p.codec.decode(swapped)-p.codec.decode(z)
                    delta*=torch.clamp(p.bound/(delta.norm(dim=-1,keepdim=True)+1e-6),max=1.)
                    x[i*k+ar,req]=(old+delta).to(x.dtype)
        last=b.last_idx.repeat(len(arms))
        logits=m.lm_head(m.model.norm(x[torch.arange(len(x),device='cuda'),last]))
        out[ix]=logits_to_lp(logits,b.option_ids.repeat(len(arms),1)).exp().view(len(arms),k,4).transpose(0,1).cpu()
        if j%32==0:print(timestr(),j,round(torch.cuda.max_memory_allocated()/1e9,2))
    stats={label+'_'+mode:fidelity(out[:,i],p0,ps) for i,(label,mode,_) in enumerate(arms)}
    json.dump(stats,open(f'runs/ordering_{key}_{name}.json','w'),indent=2)
    print(timestr(),stats)
if __name__=='__main__':evaluate(*sys.argv[1:3])
