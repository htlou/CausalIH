"""Measure transfer of interaction terms using a matched donor factorial.

Each dev swap of two groups gives four clean recipient answers and four
interventions. Keep the same two groups active in all four interventions.
Use one action donor, varying the two facts with a fixed new codebook.
Requires panel.py prepare and the cached dev suffix.
"""
import json,sys,time
import torch
import numpy as np
from causalih.scm import VARIABLES,ALL_SIDS
from checks import Design,plan,Tail,read,checks

def make_targets(cs):
    key=lambda c:(c['recipient']['world_id'],c['readout'])
    singles={(key(c),c['vars'][0]):c for c in cs if len(c['vars'])==1 and c['kind']=='swap'}
    ids=[];labels=[];wl=[];truth=[];action=[]
    for i,c in enumerate(cs):
        if c['kind']!='swap' or len(c['vars'])!=2:continue
        a,b=c['vars']
        x,z=(singles[key(c),g] for g in (a,b))
        assert x['recipient']==z['recipient']==c['recipient']
        y=np.array([c['p0'],x['ps'],z['ps'],c['ps']])
        if y[:,3].max()>.5:continue
        ids.append(i);labels.append([a,b]);wl.append(key(c)[0]);truth.append(y)
        action.append(c['readout']=='action')
        y1=c['recipient']['sid']
        y2=c['donor']['sid']
        for g in (a,b):assert y1[VARIABLES.index(g)]!=y2[VARIABLES.index(g)]
    return (np.array(ids),np.array(labels),np.unique(wl,return_inverse=True)[1],
            np.stack(truth),np.array(action))

def summarize(y,p,wi,subset=None):
    if subset is not None:y,p,wi=y[subset],p[subset],wi[subset]
    yy=(y*y).sum(1)
    pp=(p*p).sum(1)
    yp=(y*p).sum(1)
    error=np.abs(y-p).sum(1)
    size=np.abs(y).sum(1)
    z=np.stack([np.bincount(wi,weights=v) for v in (yy,pp,yp,error,size)])
    def stats(s):
        a,b,c,e,f=s
        return np.stack([c/np.maximum(a,1e-8),c/np.sqrt(np.maximum(a*b,1e-8)),
                         1-e/np.maximum(f,1e-8)],-1)
    rng=np.random.default_rng(4387)
    n=z.shape[1]
    weight=rng.multinomial(n,np.full(n,1./n),size=2000)
    vals=stats(z.sum(1));ci=np.quantile(stats(z@weight.T),[.025,.975],axis=0)
    row={'n':len(y),'TV':float(size.mean()*.5),'iv_TV':float(np.abs(p).sum(1).mean()*.5)}
    for j,t in enumerate(['slope','cos','relative']):
        row[t]=[float(vals[j]),*ci[:,j].tolist()]
    return row

def contrasts(cs,pp):
    ids,labels,wi,y,action=make_targets(cs)
    p=pp[ids]
    main=lambda a:np.stack([(a[:,3]+a[:,1]-a[:,2]-a[:,0])*.5,
                            (a[:,3]+a[:,2]-a[:,1]-a[:,0])*.5],1)
    inter=lambda a:a[:,3]-a[:,1]-a[:,2]+a[:,0]
    dy,dp=main(y),main(p)
    results={}
    for g in VARIABLES:
        i,j=np.where(labels==g)
        results[g]=summarize(dy[i,j],dp[i,j],wi[i])
    significant=np.abs(inter(y)).sum(1)*.5>=.25
    for name,subset in [('joint',None),('joint-act',action),('large',significant),('large-act',action&significant)]:
        results[name]=summarize(inter(y),inter(p),wi,subset)
    for key,idx in [('with-H',np.any(labels=='H',axis=1)),('without-H',np.all(labels!='H',axis=1))]:
        results[key]=summarize(inter(y),inter(p),wi,idx)
    return results

@torch.no_grad()
def test(m,folders):
    table,names=read(m,'panel')
    byworld={w:i for i,w in enumerate(names)}
    d=Design(m,0);given=d.indices
    donors=torch.tensor([8*byworld[c['donor']['world_id']]+ALL_SIDS.index(c['donor']['sid']) for c in d.cases])
    # For the 2-group swap, the given donor corresponds to the opposite corner 11.
    flips=torch.tensor([[4>>VARIABLES.index(g) for g in c['vars']] if len(c['vars'])==2 else [0,0] for c in d.cases])
    u,v=flips.T
    all_plans=[plan(m,x) for x in folders]
    lo=min(min(s) for s in all_plans)
    tail=Tail(m,lo);kv=d.kvs[0][:,lo-d.L0:].cuda()
    for path,site in zip(folders,all_plans):
        H=table[:,[l-d.L0 for l in sorted(site)]].cuda()
        pp=[]
        for swap in [u^v,v,u,0]:
            d.indices=(given[0],len(d.p)+(donors^swap),given[2],given[3])
            _,p=checks(d,tail,kv,site,256,None,extra=H)
            pp.append(p.numpy().astype(float))
        pred=np.stack(pp,1)
        report=contrasts(d.cases,pred)
        tag=path.split('/')[1] if path.startswith('results/') else 'final'
        stem=f"results/interact_{m}_{tag}_{path.split('/')[-1]}"
        np.save(stem+'.npy',pred)
        json.dump(report,open(stem+'.json','w'),indent=1)
        print(time.ctime(),stem)
        for key,r in report.items():
            print(key,r['n'],'mean magnitude %.3f, %.3f'%(r['TV'],r['iv_TV']),
                  'slope %.3f [%.3f,%.3f]'%tuple(r['slope']),
                  'cos %.3f relative %.3f'%(r['cos'][0],r['relative'][0]))

if __name__=='__main__':
    torch.set_num_threads(5)
    m=sys.argv[1]
    test(m,sys.argv[2:] or [f'submission/artifacts/{m}/k64'])
