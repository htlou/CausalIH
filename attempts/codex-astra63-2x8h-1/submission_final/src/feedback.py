"""Ablate only the effect of propagated edits on the second read.
Requires the ordinary development suffix and the panel of eight donor states.
This is an analysis of fixed weights, not an alternative runtime for scoring.
"""
import sys,torch,json,time,numpy as np
from checks import checks,plan,Tail,read,Design,short
from factorial import contrasts
from causalih.scm import VARIABLES,ALL_SIDS
from causalih.metrics import tv

@torch.no_grad()
def evaluate(m,root):
    sites={k:plan(m,f'{root}/artifacts/{m}/k{k}') for k in (4,16,64,256)}
    lo=min(min(s) for s in sites.values())
    tail=Tail(m,lo)
    d=Design(m,0)
    kv=d.kvs[0][:,lo-d.L0:].cuda()
    r,dd,g,j=d.indices
    table,names=read(m,'panel')
    byworld={w:i for i,w in enumerate(names)}
    donors=torch.tensor([8*byworld[c['donor']['world_id']]+ALL_SIDS.index(c['donor']['sid']) for c in d.cases])
    flips=torch.tensor([[4>>VARIABLES.index(g) for g in c['vars']] if len(c['vars'])==2 else [0,0] for c in d.cases])
    u,v=flips.T
    result={}
    for k,s in sites.items():
        d.indices=(r,dd,g,j)
        sc,p=checks(d,tail,kv,s,256,None,clean_read=True)
        stats={'scores':sc}
        print(time.ctime(),m,k,'precomputed',short(sc))
        if k==64:
            H=table[:,[l-d.L0 for l in sorted(s)]].cuda()
            pp=[]
            for swap in [u^v,v,u,0]:
                d.indices=(r,len(d.p)+(donors^swap),g,j)
                _,z=checks(d,tail,kv,s,256,None,extra=H,clean_read=True)
                pp.append(z.numpy().astype(float))
            pred=np.stack(pp,axis=1)
            stats['contrasts']=contrasts(d.cases,pred)
            print('slopes',*[round(stats['contrasts'][g]['slope'][0],4) for g in ('H','P_A','P_B','joint')])
        result[k]=stats
    json.dump(result,open(f'results/feedback_{m}.json','w'),indent=1)

if __name__=='__main__':
    torch.set_num_threads(5)
    evaluate(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else 'submission')
