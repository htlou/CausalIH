"""Learning a pre-question H feature. This code also provides the early intervention
used to cache a second trajectory for joint training with decision codecs."""
import sys,os,math,random,time,copy,json
import torch,numpy as np
from safetensors.torch import load_file,save_file
from causalih.intervene import capture,collate,option_dist
from causalih.models import load_model,make_builder
from causalih.data import read_jsonl
from causalih.scm import ALL_SIDS
from causalih.evaluate import _batches
from causalih.render import sample_codebook
from cache import timestr,info,model_key,prefix,MODELS
from augment import augment,reformat

POS='req_B_end'
def hlayers(key):
    return [15,16,17,18,19] if model_key(key)==MODELS[0] else [8,9,10,11,12,13]
def dbworlds(tag):
    ws=read_jsonl('/task/discovery/discovery.worlds.jsonl.gz')
    if tag=='disc':return ws
    f,seed=(augment,3400990) if tag=='aug1' else (reformat,1100000)
    return [f(w,seed+i//32*320,i%32) for i,w in enumerate(ws)]
def probe_states(builder,worlds,ns=4):
    rng=random.Random(1116)
    for w in worlds:
        for s in rng.sample(range(4),ns//2):
            for j in (s,s+4):
                p=builder.build(w,ALL_SIDS[j],'action',sample_codebook(rng,'action'))
                del p.input_ids[p.sites[POS]+1:]
                yield p

@torch.no_grad()
def collect(key):
    m=load_model(info(key))
    b=make_builder(info(key))
    ls=hlayers(key)
    locs=[(l,POS) for l in ls]
    for tag in ['disc','aug2']:
        path=prefix(key,tag+'_probe.st')
        if os.path.exists(path):continue
        x=torch.empty(8192,len(ls),4096,dtype=torch.bfloat16)
        ws=dbworlds(tag)
        print(timestr(),'collecting',path)
        for begin in range(0,len(ws),256):
            ps=list(probe_states(b,ws[begin:begin+256]))
            for ix in _batches(ps,list(map(len,ps)),32768,60):
                h=capture(m,collate([ps[i] for i in ix],0,'cuda'),locs)
                x[torch.tensor(ix)+begin*4]=torch.stack([h[p] for p in locs],1).bfloat16().cpu()
            print(timestr(),begin)
        save_file(dict(x=x),path)
    fit_ridge(key)
def fit_ridge(key):
    tags=['disc','aug2']
    h=torch.stack([load_file(prefix(key,tag+'_probe.st'))['x'].cuda() for tag in tags])
    y=1.-2.*(torch.arange(h.size(1),device='cuda')%2)
    # Use worlds 128:256 only as test, first 128 as validation for regularization.
    coeff={}
    for j,l in enumerate(hlayers(key)):
        z=h[:,:,j].float()
        def ridge(x,u,r):
            mu=x.mean(0)
            x=x-mu
            c=x.T@x
            w=torch.linalg.solve(c+torch.eye(x.shape[-1],device='cuda')*(c.trace()/r),x.T@u)
            return w,-mu@w
        stats=[]
        for reg in (200,1000,5000,20000):
            w,b=ridge(z[:,1024:].flatten(0,1),y[1024:].repeat(2),reg)
            score=(z[:,:512]@w+b)*y[:512]
            stats.append((float((1-score).square().mean()),reg))
        r=min(stats)[1]
        w,b=ridge(torch.cat([z[:,:512],z[:,1024:]],1).flatten(0,1),torch.cat([y[:512],y[1024:]]).repeat(2),r)
        scores=(z[:,512:1024]@w+b)*y[512:1024]
        print('H',l,r,'test',scores.gt(0).float().mean(1).tolist(),scores.mean(1).tolist())
        coeff[str(l)+'w']=w
        coeff[str(l)+'b']=b.reshape(1)
    save_file(coeff,prefix(key,'authority.st'))
def capacity(key,l):
    return json.load(open('/task/bounds/'+model_key(key)+'.json'))['bounds'][str(l)][POS]

def make_hbit(key,l):
    t=load_file(prefix(key,'authority.st'),device='cuda')
    w,b=t[str(l)+'w'],t[str(l)+'b']
    def fn(x):
        return torch.tanh((x.float()@w+b)*1024)
    return fn
if __name__=='__main__':
    torch.set_num_threads(5)
    if len(sys.argv)==2:collect(sys.argv[1])
    else:fit_ridge(sys.argv[1])
