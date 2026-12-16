"""Full-forward development activation diagnostics for decision codecs.
Run independently of the training cache. Use the public interchange routine
unchanged. Observation hooks read the activation *before* the public swap hook.
Recompute the bounded write from that observation for diagnostic purposes.
"""
import sys,os,time,torch,json,numpy as np
from torch.nn.functional import cosine_similarity
from causalih.models import load_model,model_info,load_lock,make_builder
from causalih.intervene import collate,capture,interchange_dist,_hooks,_hs
from causalih.render import Codebook
from causalih.data import load_worlds
from causalih.scm import VARIABLES
from checks import plan
from prepare import cases
from causalih.metrics import fidelity,tv

def render(builder,worlds,spec,sid=None):
    return builder.build(worlds[spec['world_id']],sid or spec['sid'],spec['readout'],
                         Codebook.from_json(spec['codebook']))

def compare(natural,edited):
    norm=natural.norm(dim=1)
    cs=cosine_similarity(natural,edited)
    ratio=edited.norm(dim=1)/norm.clamp_min(1e-7)
    return torch.stack([cs,ratio,norm],1)

@torch.no_grad()
def evaluate(m,root,bs=48,profile=False):
    torch.set_num_threads(5)
    info=model_info(load_lock(),m)
    builder=make_builder(info)
    worlds=load_worlds('/task/development/development.worlds.jsonl.gz')
    cs=cases(m)
    selected=[i for i,c in enumerate(cs) if c['label']=='change']
    budgets=(64,256) if profile else (4,16,64,256)
    prefix='profile' if profile else 'trajectory'
    models={k:plan(m,f'{root}/artifacts/{m}/k{k}') for k in budgets}
    last=info['n_layers']-1
    layers=sorted({l for sites in models.values() for l in sites})
    assert last>max(layers)
    observed=list(range(min(layers),last+1)) if profile else layers+[last]
    rows=[];masks=[]
    for i in selected:
        c=cs[i];r=c['recipient']
        rows.append((render(builder,worlds,r),render(builder,worlds,r,c['target_sid']),
                     render(builder,worlds,c['donor'])))
        masks.append([float(g in c['vars']) for g in VARIABLES])
    rank=sorted(range(len(rows)),key=lambda x:-max(len(q) for q in rows[x]))
    masks=torch.tensor(masks,device='cuda')
    model=load_model(info)
    track={k:{} for k in models}
    def record(k,key,v):
        track[k].setdefault(key,[]).append(v.detach().cpu())
    for a in range(0,len(rank),bs):
        ii=rank[a:a+bs]
        def batch(t):
            return collate([rows[i][t] for i in ii],builder.tok.pad_token_id,'cuda')
        def h(b,ls):
            hs=capture(model,b,[(l,'decision') for l in ls])
            return {i:hs[(i,'decision')] for i in ls}
        rec=batch(0);sel=masks[ii]
        obs=h(rec,observed);cf=h(batch(1),observed);don=h(batch(2),layers)
        ar=torch.arange(len(ii),device='cuda')
        for k,sites in models.items():
            order=sorted(sites)
            plans=[sites[l][0] for l in order]
            lat={p.name:p.codec.encode(don[p.layer]) for p in plans}
            mask={p.name:(sel@sites[p.layer][1])>0 for p in plans}
            before={}
            def observe(l):
                def collect(mod,inp,out):
                    before[l]=_hs(out)[ar,rec.sites['decision']].clone()
                return collect
            with _hooks(model,{l:observe(l) for l in observed}):
                dist=interchange_dist(model,rec,plans,lat,mask)
            record(k,'p',dist)
            assert torch.equal(before[order[0]].float(),obs[order[0]])
            for p in plans:
                l=p.layer;codec=p.codec
                hr=before[l].float()
                z=codec.encode(hr)
                dx=codec.decode(torch.where(mask[p.name],lat[p.name],z))-codec.decode(z)
                length=dx.norm(dim=1,keepdim=True)
                dx=dx*(p.bound/(length+1.e-6)).clamp_max(1.)
                cum=(hr+dx).to(before[l].dtype).float()-obs[l]
                natural=cf[l]-obs[l]
                record(k,'clip'+str(l),(length>p.bound).float())
                record(k,'write'+str(l),compare(natural,dx))
                record(k,'total'+str(l),compare(natural,cum))
            record(k,'end',compare(cf[last]-obs[last],before[last].float()-obs[last]))
            if profile:
                # Include unedited intermediate block outputs and apply the
                # model's own final RMSNorm independently to all three states.
                for l in observed:
                    if l not in order:
                        record(k,'total'+str(l),compare(cf[l]-obs[l],before[l].float()-obs[l]))
                def normalized(x):
                    return model.model.norm(x.to(before[last].dtype)).float()
                base=normalized(obs[last])
                record(k,'norm',compare(normalized(cf[last])-base,normalized(before[last])-base))
        if a%(bs*10)==0:print(time.ctime(),m,a,len(rank),torch.cuda.max_memory_allocated()/1e9)
    orig=np.argsort(rank)
    result={}
    y0=np.array([cs[i]['p0'] for i in selected])
    yt=np.array([cs[i]['ps'] for i in selected])
    for k,data in track.items():
        tab={key:torch.cat(lst).numpy()[orig] for key,lst in data.items()}
        path=f'results/{prefix}_{m}_k{k}'
        np.savez(path+'.npz',indices=selected,**tab)
        s={'F_pooled':float(fidelity(tab['p'],y0,yt))}
        for key,t in tab.items():
            if key=='p':continue
            if key.startswith('clip'):
                s[key]=float(t.mean())
                continue
            t=t[t[:,2]>0]
            s[key]=dict(n=len(t),cos=float(t[:,0].mean()),ratio=float(t[:,1].mean()),
                        median_ratio=float(np.median(t[:,1])))
        fp=f'results/diag_{m[0]}_k{k}_main.npy'
        if os.path.exists(fp):
            cached=np.load(fp)[selected]
            s['replay_TV']=float(tv(tab['p'],cached).mean())
        print(k,s)
        result[k]=s
    json.dump(result,open(f'results/{prefix}_{m}.json','w'),indent=1)

if __name__=='__main__':
    evaluate(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else 'submission',int(sys.argv[3]) if len(sys.argv)>3 else 48,
             profile=len(sys.argv)>4 and sys.argv[4]=='profile')
