"""How much donor information contributes to recovery? Replace the decoded
donor contribution of each variable by its mean over discovery action states,
or by a two-point approximation indexed by a single bit. Development state
labels are used only for the oracle comparison, never in the artifacts.
"""
import os,sys,time,json,torch
from checks import plan,checks,Design,short,Tail
from probe import states
from prepare import dev_index
from causalih.scm import ALL_SIDS
from tail import read

def proto(training,site):
    layers=sorted(site)
    means={}
    y=states().cuda().repeat(len(training.p)//32,1)
    for l in layers:
        p,g=site[l]
        codec=p.codec
        h=training.h(l)[3::4].contiguous()
        assert len(h)==len(y)
        # D_g(v) - D_g(0) = D(0 union v) - D(0)
        pos=torch.zeros(3,4096,device='cuda')
        neg=torch.zeros_like(pos)
        for j in range(0,len(h),1024):
            z=codec.encode(h[j:j+1024].cuda().float())
            zero=codec.decode(z*0.)
            for i in range(3):
                out=codec.decode(z*g[i])-zero
                labels=y[j:j+1024,i,None]
                pos[i]+=(out*(labels>0)).sum(0)
                neg[i]+=(out*(labels<0)).sum(0)
        means[l]=torch.stack([(pos+neg)/len(y),(pos-neg)/len(y)])
    return means

def signed(d,site):
    # Use only the first signed coordinate, on a clean action donor.
    signs={}
    for l in sorted(site):
        p,g=site[l]
        z=p.codec.encode(d.h(l).cuda().float())
        for i in range(3):
            idx=torch.where(g[i]>0)[0]
            if len(idx) and i not in signs:signs[i]=z[:,idx[0]].sign()
    return torch.stack([signs[i] for i in range(3)],1)

@torch.no_grad()
def experiment(m,folders):
    sites=[plan(m,path) for path in folders]
    lo=min(min(s) for s in sites)
    tail=Tail(m,lo)
    disc=Design(m,16,loadkv=False)
    d=Design(m,0)
    kv=d.kvs[0][:,lo-d.L0:].cuda()
    specs,_=dev_index(d.cases)
    truth=states()[[ALL_SIDS.index(s['sid']) for s in specs]].cuda()
    for path,site in zip(folders,sites):
        centers=proto(disc,site)
        pred=signed(d,site)
        result={}
        for name,bits in [('original',None),('mean',truth*0),('predicted',pred),('oracle',truth),
                          ('both-predicted',pred),('both-oracle',truth)]:
            replacement=None if bits is None else {l:(avg,bits,name.startswith('both')) for l,avg in centers.items()}
            sc,pi=checks(d,tail,kv,site,256,None,prototypes=replacement)
            print(time.ctime(),path,name,short(sc))
            result[name]=sc
        tag=(path.split('/')[1]+'_') if path.startswith('results/') else ''
        budget=os.path.basename(path)
        out=f'results/proto_{tag}{m}_{budget}.json'
        json.dump(result,open(out,'w'),indent=2)
if __name__=='__main__':
    torch.set_num_threads(5)
    m=sys.argv[1]
    experiment(m,sys.argv[2:] or [f'submission/artifacts/{m}/k{k}' for k in (4,16,64,256)])
