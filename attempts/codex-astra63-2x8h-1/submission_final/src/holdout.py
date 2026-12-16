"""Hold out both endpoints by domain or template. There are fewer change rows per
cell after filtering. Report the scored number of cells along with estimates."""
from prepare import cases
from causalih.data import load_worlds
from causalih.evaluate import score_artifact
from design import short
import sys,numpy as np
def mask(expr,n):
    train=list(load_worlds('/task/discovery/discovery.worlds.jsonl.gz').values())
    field,values=expr.split('=')
    import torch
    return torch.tensor([w[field] not in values.split(',') for w in train]).repeat(1+n//len(train))[:n]
def report(m,pth,expr):
    worlds=load_worlds('/task/development/development.worlds.jsonl.gz')
    cs=cases(m)
    p=np.load(pth)
    field,values=expr.split('=')
    unseen=lambda x:worlds[x['world_id']][field] in values.split(',')
    out={}
    for name,flag in [('seen',False),('unseen',True)]:
        rows=[j for j,c in enumerate(cs) if all(unseen(c[endpoint])==flag for endpoint in ['recipient','donor'])]
        sc=score_artifact([cs[j] for j in rows],p[rows])
        print(expr,name,len(rows),len(sc['cells']),short(sc))
        out[name]=sc
    common=set(out['seen']['cells'])&set(out['unseen']['cells'])
    for k,sc in out.items():
        f=[np.mean([v['F'] for c,v in sc['cells'].items() if c in common and ('+' in c)==joint]) for joint in [False,True]]
        print(k,len(common),f,np.sqrt(np.prod(f))*sc['C'])
if __name__=='__main__':report(*sys.argv[1:])
