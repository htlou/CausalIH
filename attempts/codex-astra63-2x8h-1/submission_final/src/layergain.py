"""Test whether changing the relative strengths of two sites matters.
The arguments are results paths to trained or combined codecs. The scalar
gain in each file is already applied. Variation is before norm clipping."""
import json,os,sys,time
import torch
from checks import Tail,Design,checks,plan

def compare(m,candidates):
    sites=[plan(m,path) for path in candidates]
    assert all(len(site)==2 for site in sites)
    lo=min(min(site) for site in sites)
    tail=Tail(m,lo)
    gains=[(1,1),(.8,1),(1,.8),(1.2,1),(1,1.2)]
    vals={path:[dict(gains=g) for g in gains] for path in candidates}
    for test in ['dev','v']:
        d=Design(m,0,test=test)
        kv=d.kvs[0][:,lo-d.L0:].cuda()
        for path,site in zip(candidates,sites):
            for row in vals[path]:
                sc,_=checks(d,tail,kv,site,256,None,gains=row['gains'])
                row[test]=sc
            print(time.ctime(),path,test,*['%.4f'%r[test]['S'] for r in vals[path]])
            if test=='v':
                print('combined',path,*['%.4f'%((2*r['dev']['S']+r['v']['S'])/3) for r in vals[path]])
                json.dump(vals[path],open(path+'/sites.json','w'),indent=1)
        del kv,d
        torch.cuda.empty_cache()
if __name__=='__main__':
    torch.set_num_threads(5)
    compare(sys.argv[1],sys.argv[2:])
