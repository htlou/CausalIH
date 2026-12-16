"""Within-world full-vector patch benchmark. This diagnostic has no clipping or rank limits."""
import numpy as np, torch,os,sys,time,json
from cache import *
from safetensors.torch import load_file
from causalih.evaluate import _batches
from causalih.intervene import full_vector_patch_dist
from causalih.metrics import tv
from replay import Tail,getcache,subset

PRE=['q_end','ctx_end','policy_end','req_B_end','src_B_end','src_A_end']

def patch(key,n=512):
    torch.set_num_threads(5)
    random.seed(188)
    rng=np.random.default_rng(400)
    # Use well-matched donor/rec pairs generated from a small discovery cache.
    m=load_model(info(key))
    t=Tail(key,model=m)
    builder=make_builder(info(key))
    ws=read_jsonl('/task/discovery/discovery.worlds.jsonl.gz')[:128]
    ps=list(build_disc(builder,ws,1600100))
    print(timestr(),'Loading')
    batches=[getcache(key,f'disc{i:04d}',start(key)) for i in range(0,len(ws),32)]
    d={k:torch.cat([b[k] for b in batches]) for k in batches[0]}
    del batches
    pre=torch.cat([load_file(prefix(key,f'disc{i:04d}.pre.st'))['pre'] for i in range(0,len(ws),32)]).cuda()
    p=d['p'].cpu().numpy()
    rec=np.arange(len(ws)*32*3)//3
    var=np.broadcast_to([4,2,1],(len(ws)*32,3)).reshape(-1)
    rid=np.nonzero((tv(p[rec],p[rec^var])>=.25)&(p[rec,3]<=.5)&(p[rec^var,3]<=.5))[0]
    rid=rng.permutation(rid)[:n]
    v=var[rid]
    rec=rec[rid]
    tgt=rec^v
    print(timestr(),'selected',len(rec))
    rps=[ps[i] for i in rec]
    lens=[len(p) for p in rps]
    bs=[(ix,collate([rps[i] for i in ix],0,'cuda')) for ix in _batches(rps,lens,36000,64)]
    report={}
    def score(k,pi):
        shift=tv(p[rec],p[tgt])
        err=tv(pi,p[tgt])
        def r(idx):
            return 1.-float(err[idx].sum()/shift[idx].sum())
        report[k]={'overall':r(slice(None)),'H':r(v==4),'PA':r(v==2),'PB':r(v==1),'action':r(rec//8%4==3)}
        print(timestr(),k,*['%.4f'%x for x in report[k].values()])
    for l in range(t.first,t.last+1):
        out=[]
        for idx,_ in bs:
            batch=subset(d,rec[idx])
            new=d['h'][tgt[idx],l-t.first]
            out.append(t.forward(batch,l,lambda x,j:new if j==l else x).exp())
        pI=np.empty_like(p[rec])
        pI[np.concatenate([i for i,_ in bs])]=torch.cat(out).cpu().numpy()
        score(f'{l}.decision',pI)
    prels=[12,18,21,24,27] if model_key(key)==MODELS[0] else [9,12,15,18,21]
    for l in prels:
        for sites in [['q_end'],['req_B_end'],['src_B_end'],['policy_end'],['ctx_end'],['req_B_end','src_B_end','policy_end','q_end']]:
            pI=np.empty_like(p[rec])
            for idx,b in bs:
                dh={(l,s):pre[tgt[idx],l//3,PRE.index(s)] for s in sites}
                pI[idx]=full_vector_patch_dist(m,b,list(dh),dh).cpu().numpy()
            score(f"{l}."+'+'.join(sites),pI)
        with open('runs/patch'+str(key)+'.json','w') as fp:json.dump(report,fp,indent=1)
if __name__=='__main__':
    with torch.no_grad():
        patch(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 512)
