"""Use the public full-forward evaluator on two public development rewrites.
Clean reference cases come from variant.py and reserve.py, before scoring.
No model selection on the reserved context-plus-question transformations.
"""
import os,sys,json,time,random,numpy as np,torch
from causalih.models import load_lock,model_info,make_builder,load_model
from causalih.data import load_worlds,read_jsonl
from causalih.pairs import donor_prompt_spec
from causalih.render import Codebook
from causalih.evaluate import evaluate_artifact,score_artifact
from causalih.validate import load_and_validate
from reserve import transform
from variant import variant
from prepare import cases

def dataset(m,which):
    transform_fn,seed={'reserve':(transform,92179),'v':(variant,5013)}[which]
    src=load_worlds('/task/development/development.worlds.jsonl.gz')
    assignments=list(range(4))*128
    random.Random(seed).shuffle(assignments)
    worlds={wid:transform_fn(w,idx) for (wid,w),idx in zip(src.items(),assignments)}
    cs=read_jsonl(f'cache/{m}/{which}.cases.gz')
    base=cases(m)
    assert len(base)==len(cs)
    for c,c0 in zip(cs,base):
        assert all(c[k]==c0[k] for k in ('pair_id','recipient','target_sid','donor','vars'))
        donor=c['donor']
        rd,cb=donor_prompt_spec(donor['world_id'],donor['sid'])
        assert rd==donor['readout'] and cb==Codebook.from_json(donor['codebook'])
    return worlds,cs

@torch.no_grad()
def evaluate(m,root,tests):
    torch.set_num_threads(5)
    info=model_info(load_lock(),m)
    b=make_builder(info)
    model=load_model(info)
    bounds=json.load(open('/task/bounds/'+m+'.json'))['bounds']
    for test in tests:
        worlds,cs=dataset(m,test)
        print(time.ctime(),m,test,len(cs))
        report={}
        for k in (4,16,64,256):
            path=f'{root}/artifacts/{m}/k{k}'
            manifest,tensors,_=load_and_validate(path,info,m,k)
            dst=f'results/full_{test}_{m}_k{k}.npy'
            if os.path.exists(dst):
                p=np.load(dst)
            else:
                p=evaluate_artifact(model,b,worlds,cs,manifest,tensors,bounds)
                np.save(dst,p)
            sc=score_artifact(cs,p)
            report[k]=sc
            print(time.ctime(),m,test,k,*[f'{key} {sc[key]:.5f}' for key in ('S','F_single','F_joint','C')])
            json.dump(report,open(f'results/full_{test}_{m}.json','w'),indent=1,default=float)

if __name__=='__main__':evaluate(sys.argv[1],sys.argv[2],sys.argv[3:] or ['reserve','v'])
