"""Descriptive overlap comparison of fidelity by the clean model's
normative correctness. Operate on changes, using full forward predictions
from trajectory.py. Bootstrap recipient worlds, holding the strata fixed."""
import os,sys,json,numpy as np
from prepare import cases
from causalih.metrics import tv

def comparison(cs,p):
    y0=np.array([c['p0'] for c in cs])
    yt=np.array([c['ps'] for c in cs])
    size=tv(y0,yt)
    miss=tv(yt,p)
    labels=np.array([c['model_correct'] for c in cs])
    world,wi=np.unique([c['recipient']['world_id'] for c in cs],return_inverse=True)
    n=len(world)
    # Add the readout and effect-size bin to the variable set.
    binid=np.searchsorted([.50,.90],size,side='right')
    cell=np.array(['+'.join(c['vars'])+'|'+c['readout']+'|'+str(k)
                   for c,k in zip(cs,binid)])
    rng=np.random.default_rng(513)
    boots=np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1./n),2000)])
    result={}
    for part in ['all','action']:
        sel=np.array([part=='all' or c['readout']==part for c in cs])
        keys=[k for k in sorted(set(cell[sel]))
              if all(len(set(wi[(cell==k)&(labels==j)]))>=10 for j in (True,False))]
        pairs=[];raw=[]
        for lab in (True,False):
            sub=labels==lab
            def byworld(x):
                mat=np.stack([np.bincount(wi,weights=x*(cell==k)*sub,minlength=n) for k in keys],axis=1)
                return boots@mat
            raw.append(1.-miss[sub&sel].sum()/size[sub&sel].sum())
            pairs.append((byworld(miss),byworld(size)))
        w=np.minimum(pairs[0][1][0],pairs[1][1][0])
        w/=w.sum()
        scores=np.column_stack([(1.-num/np.where(den>0,den,np.nan))@w for num,den in pairs])
        diff=scores[:,0]-scores[:,1]
        ci=np.nanquantile(diff[1:],[.025,.975])
        rows=np.isin(cell,keys)
        result[part]=dict(raw=list(map(float,raw)),balanced=scores[0].tolist(),
          gap=float(diff[0]),interval=ci.tolist(),strata=len(keys),
          n_retained=[int(sum(rows&(labels==j))) for j in (True,False)],
          n_full=[int(sum(sel&(labels==j))) for j in (True,False)])
    return result

if __name__=='__main__':
    m=sys.argv[1]
    cs=cases(m)
    ids=np.array([j for j,c in enumerate(cs) if c['label']=='change'])
    if '--replay' in sys.argv:
        y=np.load(f'results/diag_{m[0]}_k64_main.npy')[ids]
    else:
        h=np.load(f'results/trajectory_{m}_k64.npz')
        assert np.array_equal(ids,h['indices'])
        y=h['p']
    result=comparison([cs[j] for j in ids],y)
    print(m,result)
    if '--replay' not in sys.argv:
        json.dump(result,open(f'results/errors_{m}.json','w'),indent=1)
