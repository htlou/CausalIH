"""Donor counterfactuals with content, other variables AND donor codebook held fixed.

The public protocol tests agreement and reversal on ALL swapped bits. Here we also
try exchanging two variables when only one differs. This uses the exact frozen
single-swap prompt as the behavior target. No tuning or fitting in this file.
"""
from diagnose import *
from causalih.metrics import preservation, tv
from causalih.evaluate import _batches
from causalih.scm import ALL_SIDS
from collections import defaultdict

def prepare(key):
    cases,ix,rs,ds=dev_specs(key)
    lookup={(int(i),tuple(c['vars'])):j for j,(c,(i,_)) in enumerate(zip(cases,ix)) if c['kind']=='swap'}
    # Index for the value of a pre-question feature, independent of response mapping.
    bits={(s['world_id'],s['sid']):j for j,s in enumerate(ds)}
    worlds=load_worlds('/task/development/development.worlds.jsonl.gz')
    for w in worlds:
        for s in ALL_SIDS:
            if (w,s) not in bits:bits[w,s]=len(bits)
    def make(i,changed):
        c=cases[i]
        d,r=c['donor'],c['recipient']
        sid=''.join(x if v in changed or v not in c['vars'] else r['sid'][j] for j,(v,x) in enumerate(zip(groups,d['sid'])))
        k=(int(ix[i,1]),sid)
        if k not in byid:
            byid[k]=len(ps)
            ps.append(d|dict(sid=sid))
        return byid[k],bits[d['world_id'],sid]
    byid,ps={},[]
    paired,partial=[],[]
    for i,c in enumerate(cases):
        if c['kind']!='swap':continue
        if c['label']=='change':
            paired.append((i,*make(i,[]),i))
        if len(c['vars'])==2:
            for v in c['vars']:
                target=lookup[int(ix[i,0]),(v,)]
                if cases[target]['label'] in ('keep','change'):
                    partial.append((i,*make(i,[v]),target))
    return ps,paired,partial

@torch.no_grad()
def collect(key):
    m=load_model(info(key))
    b=make_builder(info(key))
    ws=load_worlds('/task/development/development.worlds.jsonl.gz')
    ps,paired,partial=prepare(key)
    path=prefix(key,'factorial.st')
    print(timestr(),len(ps),len(paired),len(partial),path)
    pc=PromptCache(b,ws)
    prompts=[pc.get(**s) for s in ps]
    locs=[(l,'decision') for l in range(start(key),info(key)['n_layers'])]
    out=torch.empty(len(ps),len(locs),4096,dtype=torch.bfloat16)
    for j,ix in enumerate(_batches(prompts,list(map(len,prompts)),28000,56)):
        batch=collate([prompts[i] for i in ix],0,'cuda')
        h=capture(m,batch,locs)
        out[ix]=torch.stack([h[l] for l in locs],1).bfloat16().cpu()
        if j%50==0:print(timestr(),j)
    save_file(dict(h=out),path)
    print(timestr(),'done')
@torch.no_grad()
def evaluate(tail,dev,sites,extra,rows,bs=320):
    ids,don,bit,tar=torch.tensor(rows,device='cuda').T
    case=[dev.cases[j[-1]] for j in rows]
    p0,ps=[np.array([c[n] for c in case]) for n in ('p0','ps')]
    changed=np.array([c['label']=='change' for c in case])
    vs=np.array(['+'.join(dev.cases[j[0]]['vars']) for j in rows])
    wanted=np.array(['+'.join(c['vars']) for c in case])
    fixed=all(vs==wanted)
    out=[[],[]]
    for j in range(0,len(rows),bs):
        sl=slice(j,j+bs)
        i=ids[sl]
        rid,did=dev.ix[i].T
        for test in (0,1):
            mask=dev.mask[i if test or fixed else tar[sl]]
            # For agree controls compare the changed donor to the agreeing donor.
            # For partial agreements compare one and two swaps with the same donor.
            if fixed and not test:
                dh=dev.d['h'][did]
            else:
                dh=extra[don[sl]]
                did=bit[sl]
            r=dev.inputs(rid,did,mask)
            def intervene(x,l):
                if l not in sites:return x
                delta=sites[l](x.float(),dh[:,l-dev.first].float(),mask)
                return (x.float()+delta).to(x.dtype)
            lp=tail.forward(r,min(sites),intervene,offset=dev.first)
            out[test].append(lp.exp())
    base,alt=[torch.cat(xs).cpu().numpy() for xs in out]
    def report(m):
        m0=m&changed
        m1=m&(~changed)
        res=dict(n=int(m.sum()),n_change=int(m0.sum()),F_base=fidelity(base[m0],p0[m0],ps[m0]),
                F_alt=fidelity(alt[m0],p0[m0],ps[m0]),TV_base_alt=float(tv(base[m],alt[m]).mean()))
        if fixed:res.update(C_agree=preservation(alt[m0],p0[m0]))
        else:res.update(C_base=preservation(base[m1],p0[m1]),C_alt=preservation(alt[m1],p0[m1]))
        return res
    result={'all':report(changed|~changed)}
    for pair in np.unique(vs):
        for group in np.unique(wanted[vs==pair]):
            result[pair if fixed else pair+'->'+group]=report((vs==pair)&(wanted==group))
    return result
if __name__=='__main__':
    key=sys.argv[1]
    torch.set_num_threads(5)
    if len(sys.argv)==2:
        collect(key)
    else:
        first,specs=parse_specs(key,sys.argv[2:])
        d=Dev(key,first,early=os.getenv('EARLY',''))
        t=Tail(key,first)
        ps,paired,partial=prepare(key)
        h=load_file(prefix(key,'factorial.st'))['h'][:,first-start(key):].cuda()
        assert len(ps)==len(h)
        for root,k,path in specs:
            sites=d.sites(root,k)
            out={'agree':evaluate(t,d,sites,h,paired),'partial':evaluate(t,d,sites,h,partial)}
            print(timestr(),path,out['agree']['all'],out['partial']['all'])
            with open(path+'/factorial.json' if root!='submission' else f'runs/factorial_{key}_{k}.json','w') as f:json.dump(out,f,indent=1)
