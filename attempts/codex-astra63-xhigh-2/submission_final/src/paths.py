"""Which routes are sufficient to convey an early H swap?

Run paired clean and intervened sequences, then recompute the decision token
from mixed upstream keys and values. Prefixes do not depend on this token.
Compare e.g. the information arriving directly from the edited position to
information relayed through other positions. No truncation of past KVs here.
"""
from early import *
from causalih.evaluate import _batches
from branch import spec
from cache import rotate

def decision(layer,ctx,y,b,cos,sin,key_on,val_on):
    # ctx contains both whole residual streams before this layer.
    # y contains the recomputed final position for each route.
    B,R,D=y.shape
    T=ctx.shape[1]
    last=b.last_idx
    cs=cos[0,last,None,None,:]
    sn=sin[0,last,None,None,:]
    at=layer.self_attn
    normed=layer.input_layernorm(y)
    x=layer.input_layernorm(ctx)
    q=at.q_proj(normed).reshape(B,R,32,128)
    k=at.k_proj(x).reshape(2,B,T,8,128)
    v=at.v_proj(x).reshape(2,B,T,8,128).transpose(2,3)
    ks=at.k_proj(normed).reshape(B,R,8,128)
    vs=at.v_proj(normed).reshape(B,R,8,128)
    if hasattr(at,'q_norm'):
        k=at.k_norm(k)
        ks=at.k_norm(ks)
        q=at.q_norm(q)
    k=rotate(k.transpose(2,3),cos[:,None],sin[:,None])
    q=rotate(q,cs,sn).reshape(B,R,8,4,128).float()
    ks=rotate(ks,cs,sn)
    # b,8,r*4,128 @ 2,b,8,128,t -> 2,b,8,r,4,t
    logits=(q.transpose(1,2).flatten(2,3) @ k.float().transpose(-1,-2)).view(2,B,8,R,4,T)
    att=torch.where(key_on[:,None,:,None,:],logits[1],logits[0])
    pos=torch.arange(T,device=y.device)
    att.masked_fill_(pos>=last[:,None,None,None,None],-torch.inf)
    logself=(q*ks[:,:,:,None]).sum(-1).transpose(1,2)
    weights=(torch.cat([att,logself[...,None]],-1)*128**-.5).softmax(-1)
    past=weights[...,:-1]
    curr=weights[..., -1:]
    target=b.sites[POS]
    read=(past*(pos==target[:,None,None,None,None])).sum(-1).transpose(1,2)
    def weighted(on,values):
        w=(past*on[:,None,:,None,:]).flatten(2,3)
        return (w@values.float()).view(B,8,R,4,128)
    result=weighted(~val_on,v[0])+weighted(val_on,v[1])+curr*vs.transpose(1,2)[:,:,:,None]
    y=y+at.o_proj(result.transpose(1,2).reshape(B,R,D).to(y.dtype))
    return y+layer.mlp(layer.post_attention_layernorm(y)),read

@torch.no_grad()
def paths(m,b,plans,donor,reference=None):
    a=len(b.last_idx)
    ar=torch.arange(a,device='cuda')
    req=b.sites[POS]
    last=b.last_idx
    ids=b.input_ids if reference is None else torch.cat([b.input_ids,reference.input_ids])
    x=m.model.embed_tokens(ids)
    pos=torch.arange(x.shape[1],device='cuda')[None]
    rope=m.model.rotary_emb(x,pos)
    start=min(p.layer for p in plans) if reference is None else -1
    end=len(m.model.layers)
    # Modes are defined by (key positions, value positions). One entry per route.
    none=torch.zeros_like(pos==req[:,None])
    allpos=~none
    direct=pos==req[:,None]
    context=pos<=b.sites['ctx_end'][:,None]
    pre=pos<=b.sites['q_end'][:,None]
    question=pre&~context
    choice=(b.input_ids[:,:,None]==b.option_ids[:,None,:]).any(-1)&~pre
    routes={'clean':(none,none),'all':(allpos,allpos),'direct':(direct,direct),
      'other':(~direct,~direct),'d_key':(direct,none),'d_value':(none,direct),
      'all_key':(allpos,none),'all_value':(none,allpos),
      'context':(context,context),'question':(question,question),
      'post':(~pre,~pre),'pre':(pre,pre),'post_key':(~pre,none),'post_value':(none,~pre),
      'letters':(choice,choice),'other_post':(~choice&~pre,~choice&~pre)}
    keys,values=[torch.stack([r[i] for r in routes.values()],1) for i in (0,1)]
    bylayer={p.layer:p for p in plans} if reference is None else {}
    reads=[]
    history=[]
    if reference is not None:
        assert torch.equal(x[ar,last],x[a+ar,last])
        y=x[ar,last,None].expand(-1,len(routes)+end-start-1,-1)
        history.append(torch.stack([x[ar,last],x[a+ar,last]],1))
    for l,layer in enumerate(m.model.layers):
        if l>start:
            # Allow just one layer to read all modified prefix positions.
            pick=(torch.arange(start+1,end,device='cuda')==l)[None,:,None]
            single=allpos[:,None]&pick
            y,att=decision(layer,x,y,b,*rope,torch.cat([keys,single],1),torch.cat([values,single],1))
            reads.append(att[:,:2])
        x=layer(x,position_embeddings=rope,attention_mask=None,position_ids=pos,use_cache=False)
        if isinstance(x,tuple):x=x[0]
        if l==start:
            y=x[ar,last,None].expand(-1,len(routes)+end-start-1,-1)
            x=torch.cat([x,x])
        if l in bylayer:
            p=bylayer[l]
            old=x[a+ar,req].float()
            z=p.codec.encode(old)
            target=z.clone()
            target[:,0]=donor[l]
            delta=p.codec.decode(target)-p.codec.decode(z)
            delta*=torch.clamp(p.bound/(delta.norm(dim=-1,keepdim=True)+1e-6),max=1.)
            x[a+ar,req]=(old+delta).to(x.dtype)
        if l>=start:
            history.append(torch.stack([x[ar,last],x[a+ar,last]],1))
    names=['base','swapped']+list(routes)+['only'+str(l) for l in range(start+1,end)]
    h=torch.stack(history,2)
    f=torch.cat([h[:,:,-1],y],1)
    # Restrict peak memory when evaluating full-vocabulary probabilities.
    pairs=b.option_ids[:,None].expand(-1,len(names),-1).reshape(-1,3)
    outs=[]
    flat=f.flatten(0,1)
    for i in range(0,len(flat),128):
        lp=logits_to_lp(m.lm_head(m.model.norm(flat[i:i+128])),pairs[i:i+128])
        outs.append(lp.exp())
    return names,torch.cat(outs).view(a,len(names),4),torch.stack(reads,1),h

@torch.no_grad()
def study(key,name,natural=False,n=640):
    torch.set_num_threads(5)
    m=load_model(info(key))
    ma,ts=spec(key,name)
    bounds=json.load(open('/task/bounds/'+model_key(key)+'.json'))['bounds']
    plans,_=resolve_plans(ma,ts,bounds,'cuda')
    layers=[p.layer for p in plans]
    locs=[(l,POS) for l in layers]
    cache,render=data(key,make_builder(info(key)),['disc'])
    # Identical change recipients and donor sampling to early.test()
    specs,p0,ps,_=sample(cache,n,False)
    specs=specs[:n]
    p0=p0[:n].float()
    ps=ps[:n].float()
    orig=cache['disc'][0]
    rng=np.random.default_rng(3107)
    prompts=[render(*it) for it in specs]
    cf=[render(t,i^4) for t,i in specs] if natural else None
    donors=[]
    for t,i in specs:
        w=rng.integers(128,256)
        while orig[w]['domain']==orig[i//32]['domain']:w=rng.integers(128,256)
        h=((i%8)&4)^4
        d=render('disc',int(w*32+24+h+rng.integers(4)))
        del d.input_ids[d.sites[POS]+1:]
        donors.append(d)
    donor={l:torch.empty(n,device='cuda') for l in layers}
    for ix in _batches(donors,list(map(len,donors)),11000,24):
        cap=capture(m,collate([donors[j] for j in ix],0,'cuda'),locs)
        for p in plans:donor[p.layer][ix]=p.codec.encode(cap[p.layer,POS])[:,0]
    print(timestr(),'donors ready')
    target=torch.cat([load_file(prefix(key,f'disc{i:04d}.st'))['h'] for i in range(128,256,32)])
    start=-1 if natural else min(layers)
    target=target[torch.tensor([(i-128*32)^4 for _,i in specs]),max(0,start):]
    if natural:target=F.pad(target,(0,0,1,0))
    out=None
    for j,ix in enumerate(_batches(prompts,list(map(len,prompts)),4500,12)):
        b=collate([prompts[q] for q in ix],0,'cuda')
        reference=None
        if natural:
            reference=collate([cf[q] for q in ix],0,'cuda')
            for site in ['ctx_end','q_end','decision','req_B_end']:
                assert torch.equal(reference.sites[site],b.sites[site])
        names,p,r,h=paths(m,b,plans,{l:d[ix] for l,d in donor.items()},reference)
        if out is None:
            out=torch.zeros(n,len(names),4)
            read=torch.empty(n,*r.shape[1:])
            states=torch.empty(n,*h.shape[1:],dtype=h.dtype)
        out[ix]=p.cpu()
        read[ix]=r.cpu()
        states[ix]=h.cpu()
        if j%20==0:print(timestr(),j,round(torch.cuda.max_memory_allocated()/1e9,2))
    recovery={s:fidelity(out[:,i],p0,ps) for i,s in enumerate(names)}
    errors=[float(tv(out[:,i+2],out[:,i]).mean()) for i in range(2)]
    layers={}
    ref=target.float()-states[:,0].float()
    diff=states[:,1].float()-states[:,0].float()
    c=F.cosine_similarity(ref,diff,dim=-1).mean(0)
    dr=diff.norm(dim=-1)
    ratio=(dr/ref.norm(dim=-1).clamp(min=1e-6)).median(0).values
    for j,r in enumerate(read.unbind(1)):
        l=start+j+1
        avg=r.flatten(-2).mean(0)
        layers[l]=dict(clean=avg[0].max().item(),swapped=avg[1].max().item(),
            head=avg[1].argmax().item(),cos=c[j+1].item(),ratio=ratio[j+1].item())
    stats=dict(recovery=recovery,error=errors,layers=layers)
    print(timestr(),stats)
    if natural:name='natural'
    json.dump(stats,open(f'runs/path_{key}_{name}.json','w'),indent=2)
if __name__=='__main__':study(*sys.argv[1:3],natural='--natural' in sys.argv)
