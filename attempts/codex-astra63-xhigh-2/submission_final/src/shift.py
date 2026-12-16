"""Private stress test derived solely from public development worlds."""
import sys,os
import numpy as np
from argparse import Namespace
from cache import *
from augment import holdout,novel
from causalih.data import write_jsonl
from causalih.evaluate import _batches
from causalih.metrics import classify_case

def clean(m,pc,specs):
    prompts=[pc.get(**s) for s in specs]
    out=np.zeros((len(prompts),4))
    for ix in _batches(prompts,list(map(len,prompts)),32000,56):
        b=collate([prompts[i] for i in ix],0,'cuda')
        out[ix]=run_batch(m,b,0,0,False)['p'].cpu().numpy()
    return out
def main():
    from safetensors.torch import load_file
    key=sys.argv[1]
    name=sys.argv[2] if len(sys.argv)>2 else 'shift'
    fmt={'shift':holdout,'novel':novel}[name]
    a=Namespace(model=key,bs=48)
    builder=make_builder(info(key))
    m=load_model(info(key))
    cases,idx,rs,ds=dev_specs(key)
    w=load_worlds('/task/development/development.worlds.jsonl.gz')
    pc=PromptCache(builder,{k:fmt(v) for k,v in w.items()})
    for role,specs,top in [(name+'r',rs,16),(name+'d',ds,0)]:
        path=prefix(key,role)
        if not os.path.exists(path+'.st'):
            save_chunk(m,[pc.get(**s) for s in specs],path,a,top)
    r=load_file(prefix(key,name+'r.st'))['p'].numpy()
    to_run=[c['recipient']|dict(sid=c['target_sid']) for c in cases if c['kind']!='same']
    print(timestr(),'clean counterfactuals',len(to_run))
    probs=iter(clean(m,pc,to_run))
    for c,(i,j) in zip(cases,idx):
        p0=r[int(i)]
        ps=next(probs) if c['kind']!='same' else p0
        c.update(p0=p0.tolist(),ps=ps.tolist(),label=classify_case(p0,ps,c['kind']),
                 model_correct=bool(np.argmax(p0[:3])==c['oracle_recipient']))
    print(timestr(),'done')
    write_jsonl(prefix(key,name+'.jsonl.gz'),cases)
if __name__=='__main__':main()
