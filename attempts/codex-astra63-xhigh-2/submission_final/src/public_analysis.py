"""Full forward-pass analysis of the selected artifacts on public development.

Uses the task's evaluator and scorer as provided. Also tests a controlled
donor counterfactual at the largest budget, using the same intervention engine.
The extra cases never enter the benchmark scores.
"""
import sys
import argparse
from pathlib import Path
import json
import numpy as np
from causalih.models import make_builder,load_model
from causalih.data import load_worlds,read_jsonl
from causalih.evaluate import evaluate_artifact,score_artifact
from causalih.validate import load_and_validate
from causalih.metrics import tv, fidelity, preservation
from cache import timestr,model_key,info
from factorial import prepare

def matched(cases,pi):
    # Coarsened exact matching on intervention, question and effect magnitude.
    # Give each stratum weight proportional to size of its smaller group.
    p0,ps=[np.array([c[k] for c in cases]) for k in ('p0','ps')]
    effect=tv(p0,ps)
    err=tv(pi,ps)
    ok=np.array([c['model_correct'] for c in cases])
    right=np.array([c['oracle_target'] for c in cases])==ps[:,:3].argmax(1)
    strata={}
    for i,c in enumerate(cases):
        if c['label']!='change':continue
        key=tuple(c['vars']),c['readout'],int(np.searchsorted([.4,.55,.7,.85,.95],effect[i]))
        strata.setdefault(key,[]).append(i)
    def compare(good,action):
        num,den=np.zeros(2),np.zeros(2)
        ns=np.zeros(2,dtype=int)
        total=0
        groups=0
        for k,ids in strata.items():
            if action and k[1]!='action':continue
            split=np.array(ids)[good[ids]],np.array(ids)[~good[ids]]
            weight=min(map(len,split))
            if weight<3:continue
            num+=weight*np.array([err[i].mean() for i in split])
            den+=weight*np.array([effect[i].mean() for i in split])
            ns+=list(map(len,split))
            total+=weight
            groups+=1
        return dict(fidelity=(1.-num/den).clip(0,1).tolist(),counts=ns.tolist(),pairs=total,strata=groups)
    return {prefix+g:compare(okay,focus) for prefix,focus in [('all_',False),('action_',True)]
            for g,okay in [('recipient',ok),('target',right)]}

def donor_diagnostics(key,cases,actual,run,dest,partial):
    alt,paired,rows=prepare(key)
    agreement=[cases[i]|dict(donor=alt[other]) for i,other,_,_ in paired]
    pc=run(agreement)
    np.save(str(dest)+'_agree.npy',pc)
    p0,ps=[np.array([c[k] for c in agreement]) for k in ('p0','ps')]
    pb=actual[[i for i,_,_,_ in paired]]
    vs=np.array(['+'.join(c['vars']) for c in agreement])
    def result(ids):
        return dict(n=int(ids.sum()),original=fidelity(pb[ids],p0[ids],ps[ids]),
           agree=fidelity(pc[ids],p0[ids],ps[ids]),C=preservation(pc[ids],p0[ids]),
           shift=float(tv(pb[ids],pc[ids]).mean()))
    data=dict(agree={v:result(vs==v) for v in np.unique(vs)})
    print(timestr(),data)
    Path(str(dest)+'_donor.json').write_text(json.dumps(data,indent=2))
    if partial:
        # Same donor in both arms, a single differing variable vs both variables.
        # The behavior target is the corresponding public single change/keep.
        singles=[cases[t]|dict(donor=alt[d]) for i,d,b,t in rows]
        doubles=[s|dict(vars=cases[i]['vars']) for s,(i,_,_,_) in zip(singles,rows)]
        single=run(singles)
        double=run(doubles)
        np.savez(str(dest)+'_partial.npz',single=single,double=double)
        p0,ps=[np.array([c[k] for c in singles]) for k in ('p0','ps')]
        idx=np.array([c['label']=='change' for c in singles])
        data['partial']=dict(n=int(len(single)),change=int(idx.sum()),F_single=fidelity(single[idx],p0[idx],ps[idx]),
            F_double=fidelity(double[idx],p0[idx],ps[idx]),C_single=preservation(single[~idx],p0[~idx]),
            C_double=preservation(double[~idx],p0[~idx]),output_tv=float(tv(single,double).mean()))
        Path(str(dest)+'_donor.json').write_text(json.dumps(data,indent=2))
        print(timestr(),data['partial'])

def public_analysis(args):
    key=args.model
    name=model_key(key)
    worlds=load_worlds('/task/development/development.worlds.jsonl.gz')
    cases=read_jsonl(f'/task/development/cases.{name}.development.jsonl.gz')
    bounds=json.load(open(f'/task/bounds/{name}.json'))['bounds']
    builder=make_builder(info(key))
    m=load_model(info(key))
    Path('runs').mkdir(exist_ok=True)
    summary={}
    path=Path(args.submission)
    for k in map(int,args.budgets.split(',')):
        man,t,_=load_and_validate(str(path/'artifacts'/name/f'k{k}'),info(key),name,k)
        dest=Path(f'runs/analysis_{key}_{k}')
        def run(samples):
            print(timestr(),name,k,'n',len(samples),flush=True)
            return evaluate_artifact(m,builder,worlds,samples,man,t,bounds,device='cuda')
        pi=run(cases)
        summary[k]=score_artifact(cases,pi)
        np.save(str(dest)+'.npy',pi)
        match=matched(cases,pi)
        Path(str(dest)+'_match.json').write_text(json.dumps(match,indent=2))
        Path(f'runs/exact_{key}.json').write_text(json.dumps(summary,indent=2))
        print(timestr(),name,k,'S',summary[k]['S'],'matched',match,flush=True)
        if args.donor==k:
            donor_diagnostics(key,cases,pi,run,dest,args.partial)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=('0','1'))
    p.add_argument('--submission',default='submission')
    p.add_argument('--budgets',default='4,16,64,256')
    p.add_argument('--donor',type=int,default=256)
    p.add_argument('--partial',action='store_true')
    public_analysis(p.parse_args())
