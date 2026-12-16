"""Cache alternate decision trajectories for a binary early H feature.

Its context coordinates never swap. At inference the evaluator uses the actual
continuous saturated score. Here we can precompute both signs without knowing a
donor, so long as we use the same early artifact for the whole experiment.
For two early layers this approximation assumes the two clean classifiers agree.
The later site always re-encodes the intervened recipient.
"""
import os,sys,torch,json,numpy as np
from cache import *
from early import POS
from safetensors.torch import load_file,save_file
from causalih.validate import load_and_validate
from causalih.evaluate import resolve_plans
from causalih.intervene import capture
from artifact import write
from augment import holdout,reformat,augment,novel

def spec(key,name):
    k=next(k for k in (4,16,64) if os.path.exists(f'runs/{name}/artifacts/{model_key(key)}/k{k}/manifest.json'))
    root=f'runs/{name}/artifacts/{model_key(key)}/k{k}'
    m,t,_=load_and_validate(root,info(key),model_key(key),k)
    assert all(e['dims']==[0] for e in m['groups']['H'])
    assert all(s['position']==POS for s in m['sites'])
    return m,t
def graft(key,name,base,k,cap):
    m,t,_=load_and_validate(f'runs/{base}/artifacts/{model_key(key)}/k{k}',info(key),model_key(key),k)
    em,et=spec(key,name)
    em['budget']=cap
    for site in m['sites']:
        old=site['name']
        s='z'+old
        em['sites'].append(site|dict(name=s,codec=s))
        em['codecs'][s]=m['codecs'][site['codec']]
        for g,es in m['groups'].items():
            for e in es:
                if e['site']==old:em['groups'].setdefault(g,[]).append(dict(site=s,dims=e['dims']))
    assert not et.keys()&t.keys()
    return write(em,t|et,'runs/'+name+'_'+base)
def join(early,key,k):
    if not early:
        from artifact import new
        return new(key,k),{}
    m,t=spec(key,early)
    m['budget']=k
    return m,t
def getbits(key,name):
    return load_file(prefix(key,name+'_donor.st'))['bit']
@torch.no_grad()
def build(a):
    key=a.model
    m,t=spec(key,a.name)
    bounds=json.load(open('/task/bounds/'+model_key(key)+'.json'))['bounds']
    plans,_=resolve_plans(m,t,bounds,'cuda')
    a.early={p.layer:p for p in plans}
    assert len(a.early)==len(plans)
    b=make_builder(info(key))
    model=load_model(info(key))
    print(timestr(),'building early branch',a.name)
    if a.dev or a.novel:
        cases,ix,rs,ds=dev_specs(key)
        ws=load_worlds('/task/development/development.worlds.jsonl.gz')
        if a.novel:ws={k:novel(v) for k,v in ws.items()}
        pc=PromptCache(b,ws)
        # Include all eight donor states for diagnostics. The early position precedes all appendices.
        ordered=[(s['world_id'],s['sid']) for s in ds]
        have=set(ordered)
        ordered+=[(w,s) for w in ws for s in ALL_SIDS if (w,s) not in have]
        rng=random.Random(1011)
        prompts=[b.build(ws[w],s,'action',sample_codebook(rng,'action')) for w,s in ordered]
        scores=torch.zeros(len(prompts))
        loc=min(a.early),POS
        for i in range(0,len(prompts),56):
            h=capture(model,collate(prompts[i:i+56],0,'cuda'),[loc])[loc]
            scores[i:i+56]=a.early[loc[0]].codec.encode(h)[:,0].cpu()
        save_file(dict(bit=scores),prefix(key,a.name+('_novel' if a.novel else '')+'_donor.st'))
        gold=torch.tensor([1. if s.startswith('A') else -1. for _,s in ordered])
        print('donor sign accuracy',float((scores*gold>0).float().mean()),'soft',float((scores.abs()<.999).float().mean()))
        for variant in (['novel'] if a.novel else ['dev','shift']):
            path=prefix(key,a.name+'_'+variant+'r')
            if os.path.exists(path+'.st'):continue
            pc=PromptCache(b,ws if variant!='shift' else {k:holdout(v) for k,v in ws.items()})
            save_chunk(model,[pc.get(**s) for s in rs],path,a,16)
    ws=list(load_worlds('/task/discovery/discovery.worlds.jsonl.gz').values())
    for i in range(a.begin,a.end,32):
        for tag in a.tags.split('+'):
            path=prefix(key,a.name+'_'+tag+f'{i:04d}')
            if os.path.exists(path+'.st'):continue
            variant,seed={'disc':(None,1600100),'aug1':(augment,3400990),'aug2':(reformat,1100000)}[tag]
            ps=list(build_disc(b,ws[i:i+32],seed+i*10,variant))
            save_chunk(model,ps,path,a,16)
if __name__=='__main__':
    torch.set_num_threads(5)
    p=argparse.ArgumentParser()
    p.add_argument('model')
    p.add_argument('name')
    p.add_argument('--begin',type=int,default=0)
    p.add_argument('--end',type=int,default=0)
    p.add_argument('--tags',default='disc+aug1')
    p.add_argument('--novel',action='store_true')
    p.add_argument('--dev',action='store_true')
    p.add_argument('--bs',type=int,default=48)
    build(p.parse_args())
