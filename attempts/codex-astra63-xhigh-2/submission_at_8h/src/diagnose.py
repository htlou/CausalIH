"""Interpreting held-out interventions, including dependence on donor identity, and activation fidelity."""
from replay import *
from cache import *
from causalih.metrics import fidelity
from causalih.pairs import donor_prompt_spec
from causalih.intervene import capture
from safetensors.torch import save_file
from artifact import groups

@torch.no_grad()
def compute_targets(key):
    # Hidden states on the *natural* dev counterfactual. Also complete any missing donor states.
    builder=make_builder(info(key))
    m=load_model(info(key))
    cases,_,_,ds=dev_specs(key)
    worlds=load_worlds('/task/development/development.worlds.jsonl.gz')
    pc=PromptCache(builder,worlds)
    specs=[c['recipient']|dict(sid=c['target_sid']) for c in cases if c['label']=='change']
    present={(s['world_id'],s['sid']) for s in ds}
    for wid in worlds:
        for sid in ALL_SIDS:
            if (wid,sid) not in present:
                ro,cb=donor_prompt_spec(wid,sid)
                specs.append(dict(world_id=wid,sid=sid,readout=ro,codebook=cb.to_json()))
    ps=[pc.get(**s) for s in specs]
    print(timestr(),'capturing',len(ps))
    order=sorted(range(len(ps)),key=lambda i:-len(ps[i]))
    locs=[(l,'decision') for l in range(start(key),info(key)['n_layers'])]
    out=torch.empty(len(ps),len(locs),4096,dtype=torch.bfloat16)
    for i in range(0,len(ps),64):
        ix=order[i:i+64]
        b=collate([ps[j] for j in ix],0,'cuda')
        h=capture(m,b,locs)
        out[ix]=torch.stack([h[l] for l in locs],1).bfloat16().cpu()
    save_file(dict(h=out),prefix(key,'dev_cf.st'))
    print(timestr(),'complete')

def get_control(dev):
    # For every change, donor from the same world as the original donor and the same
    # nonintervened bits but original recipient values of intervened bits.
    _,_,_,ds=dev_specs(dev.key)
    cf=load_file(prefix(dev.key,'dev_cf.st'))['h'][:,dev.first-start(dev.key):]
    worlds=load_worlds('/task/development/development.worlds.jsonl.gz')
    byid={(s['world_id'],s['sid']):i for i,s in enumerate(ds)}
    n=sum(s['label']=='change' for s in dev.cases)
    for wid in worlds:
        for sid in ALL_SIDS:
            if (wid,sid) not in byid:byid[wid,sid]=len(byid)
    h=torch.cat([dev.d['h'],cf[n:].cuda()])
    assert len(byid)==len(h)
    d=[]
    for j,c in enumerate(dev.cases_active):
        sid=list(c['donor']['sid'])
        if c['label']=='change':
            for v in c['vars']:
                i=groups.index(v)
                sid[i]=c['recipient']['sid'][i]
        d.append(byid[c['donor']['world_id'],''.join(sid)])
    return cf[:n].cuda(),h,torch.tensor(d,device='cuda')

def avg(x):
    return x.mean().item()
def measure(p0,ps,pi,pc,ix):
    return dict(n=int(ix.sum()),F=fidelity(pi[ix],p0[ix],ps[ix]),
        sameF=fidelity(pc[ix],p0[ix],ps[ix]),sameShift=float(np.abs(pc[ix]-p0[ix]).sum(-1).mean()/2),
        donorTV=float(np.abs(pi[ix]-pc[ix]).sum(-1).mean()/2))
@torch.no_grad()
def study(dev,tail,targets,root,k,bs=256):
    cf,h,sameid=targets
    entries=dev.cases_active
    sites=dev.sites(root,k)
    changes=np.array([c['label']=='change' for c in entries])
    hv=np.array(['+'.join(c['vars']) for c in entries])[changes]
    hv_read=np.array([c['readout'] for c in entries])[changes]
    active=dev.sub[torch.from_numpy(changes).cuda()]
    sc=sameid[torch.from_numpy(changes).cuda()]
    cos,ratio,mag=[{l:[] for l in sites} for _ in range(3)]
    outputs=[[],[]]
    for i in range(0,len(active),bs):
        ix=active[i:i+bs]
        rid,did=dev.ix[ix].T
        mask=dev.mask[ix]
        for j,di in enumerate([did,sc[i:i+bs]]):
            r=dev.inputs(rid,di,mask)
            def intervene(x,l):
                if l not in sites:return x
                delta=sites[l](x.float(),h[di,l-dev.first].float(),mask)
                if j==0:
                    diff=cf[i:i+len(ix),l-dev.first].float()-dev.r['h'][rid,l-dev.first].float()
                    n=delta.norm(dim=-1)
                    cos[l].append(F.cosine_similarity(diff,delta))
                    ratio[l].append(n/diff.norm(dim=-1).clamp_min(1e-6))
                    mag[l].append(n/bound(dev.key,l))
                return (x.float()+delta).to(x.dtype)
            outputs[j].append(tail.forward(r,min(sites),intervene,offset=dev.first).exp())
    pi,pc=[torch.cat(x).cpu().numpy() for x in outputs]
    p0,ps=[np.array([c[key] for c in entries if c['label']=='change']) for key in ('p0','ps')]
    overall=measure(p0,ps,pi,pc,hv!='')
    outcomes={v:measure(p0,ps,pi,pc,hv==v) for v in np.unique(hv)}
    readouts={r:measure(p0,ps,pi,pc,hv_read==r) for r in np.unique(hv_read)}
    stats={}
    for l in sites:
        c,rt,m=[torch.cat(s[l]) for s in [cos,ratio,mag]]
        stats[l]=dict(cos=avg(c),median_ratio=rt.median().item(),mean_ratio=avg(rt),
                      bound_frac=avg(m),clipped=avg((m>=.9999).float()))
    return dict(overall=overall,byvar=outcomes,byreadout=readouts,activation=stats)
def parse_specs(key,args):
    specs=[]
    first=100
    for spec in args:
        name,k=spec.rsplit(':',1)
        root='submission' if name=='submission' else 'runs/'+name
        path=f'{root}/artifacts/{model_key(key)}/k{k}'
        m=json.load(open(path+'/manifest.json'))
        first=min(first,min(s['layer'] for s in m['sites'] if s['position']=='decision'))
        specs.append((root,int(k),path))
    return first,specs
if __name__=='__main__':
    key=sys.argv[1]
    if len(sys.argv)==2:compute_targets(key)
    else:
        first,specs=parse_specs(key,sys.argv[2:])
        d=Dev(key,first,early=os.getenv('EARLY',''))
        t=Tail(key,first)
        targets=get_control(d)
        for root,k,path in specs:
            out=study(d,t,targets,root,k)
            print(timestr(),path,out['overall'],out['activation'])
            json.dump(out,open(path+'/study.json' if root!='submission' else f'runs/study_{key}_{k}.json','w'),indent=1)
