"""First-site geometric diagnostics, independent of cached attention replay.

For single changes compare the actual cosine to the best possible cosine in
the active decoder span. Compare that span to principal directions of true
discovery changes, with the rank matched within each variable. The alternative
principal directions are descriptive only and never used in these edits.
"""
import os,sys,glob
import torch
import torch.nn.functional as F
from combine import read_model
from causalih.codec import build_codecs
from prepare import cases,dev_index,VARIABLES
from tail import start_layer,read,bounds
from design import Design,BITS

def reference(m,l,rank=32):
    # The two orientations of a single flip have identical outer products.
    disc=Design(m,16,loadkv=False)
    z=disc.batcher([l,l+2]).h[:,0]
    p=disc.p
    a=torch.arange(len(p))
    axes=[]
    for mask in BITS:
        b=a^(4*mask)
        ok=(a<b)&(p[:,3]<=.5)&(p[b,3]<=.5)&((p-p[b]).abs().sum(1)>=.5)
        diff=F.normalize(z[b[ok]].float()-z[a[ok]].float(),dim=-1)
        # Top eigenvectors of the second moment of unit directions.
        e,v=torch.linalg.eigh((diff.T@diff).double())
        axes.append(v[:,-rank:].flip(1).float().contiguous())
    return axes

def report(m,tags):
    l=start_layer(m)+4
    b=bounds(m)[l]
    cs=cases(m)
    _,(rr,dd)=dev_index(cs)
    h=read(m,'dev')['h'][:,l].float()
    ids,ht=read(m,'targets')
    ht=ht[:,l].float()
    active=torch.tensor([VARIABLES.index(cs[i]['vars'][0]) if len(cs[i]['vars'])==1 else -1 for i in ids])
    natural=ht-h[torch.tensor(rr)[ids]]
    axes=reference(m,l)
    print(m,'layer',l,'columns: cos, possible, PCA, mean squared possible, mean squared PCA, random, mean norm ratio, clip rate')
    for name in tags:
        paths=glob.glob(f'results/{name}/{m}/k*/manifest.json')
        if not paths:continue
        man,t=read_model(os.path.dirname(paths[0]))
        first=min(man['sites'],key=lambda x:x['layer'])
        assert first['layer']==l
        spec=man['codecs'][first['codec']]
        codec=build_codecs(man,t)[first['codec']]
        weight=t[spec['decoder'][0]['weight']]
        z=codec.encode(h)
        records=[];ranks=[]
        for g,v in enumerate(VARIABLES):
            group=next(x['dims'] for x in man['groups'][v] if x['site']==first['name'])
            mat=weight[:,group]
            ortho,sig,_=torch.linalg.svd(mat,full_matrices=False)
            rank=int((sig>1.e-6*sig[0]).sum())
            ranks.append(rank)
            choose=(active==g)&(natural.norm(dim=1)>0)
            pairs=ids[choose]
            actual=natural[choose]
            dz=z[torch.tensor(dd)[pairs]][:,group]-z[torch.tensor(rr)[pairs]][:,group]
            intervention=dz@mat.T
            cos=F.cosine_similarity(actual,intervention)
            best=(F.normalize(actual,dim=1)@ortho[:,:rank]).norm(dim=1)
            pca=(F.normalize(actual,dim=1)@axes[g][:,:rank]).norm(dim=1)
            assert rank<=axes[g].shape[1] and (cos<=best+.00005).all()
            size=intervention.norm(dim=1)
            ratio=size.clamp_max(b)/actual.norm(dim=1)
            records.append(torch.stack([cos,best,pca,best.square(),pca.square(),
                    torch.full_like(best,rank/4096.),ratio,(size>b).float()],dim=1))
        values=torch.cat(records)
        print(name,len(values),ranks,*['%.5f'%x for x in values.mean(0).tolist()],flush=True)
if __name__=='__main__':
    torch.set_num_threads(5)
    report(sys.argv[1],sys.argv[2:] or ['abldasa','abllin2','ablmlp2','ablaux2l','ablaux2','reglarge','matchangle','broadwhite','latentbig'])
