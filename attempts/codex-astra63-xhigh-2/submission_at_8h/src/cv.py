"""Cross-fit on splits defined by recipient AND donor. No world of either excluded group may enter the fit."""
import argparse,gc,json,itertools,os,sys
from copy import copy
import numpy as np
import torch
from causalih.data import load_worlds
from causalih.evaluate import score_artifact
from fit import train,Data,Tail,Dev,parser
from cache import model_key,timestr

def cv(a,mode):
    disc=list(load_worlds('/task/discovery/discovery.worlds.jsonl.gz').values())[:a.n]
    worlds=load_worlds('/task/development/development.worlds.jsonl.gz')
    key=a.model
    first,last=min(map(int,a.layers.split(','))),max(map(int,a.layers.split(',')))
    tail=Tail(key,first)
    dev=Dev(key,first)
    ds=Data(key,first,a.n,a.tag,True,True,last)
    def folds(field):
        if field=='matched_family':
            family='template_family'
            sizes=[len({worlds[c[role]['world_id']][family] for role in ('recipient','donor')}) for c in dev.cases_active]
            order=np.random.default_rng(1211).permutation(len(disc))
            for count in (1,2):
                yield str(count),order[:round(a.n*(4-count)/4)],np.flatnonzero(np.array(sizes)==count)
            return
        if field=='matched_size':
            n=round(a.n*2./3)
            yield 'random', np.random.default_rng(1211).permutation(len(disc))[:n],np.arange(len(dev.cases_active))
            return
        buckets={}
        for i,c in enumerate(dev.cases_active):
            skip=tuple(sorted({worlds[c[role]['world_id']][field] for role in ('recipient','donor')}))
            buckets.setdefault(skip,[]).append(i)
        for skip,rows in sorted(buckets.items()):
            inds=[i for i,w in enumerate(disc) if w[field] not in skip]
            yield '-'.join(skip),inds,np.array(rows)
    for field in mode.split(','):
        chosen=np.full((len(dev.cases_active),4),np.nan)
        summary=[]
        for skip,inds,rows in folds(field):
            cfg=copy(a)
            cfg.name=f'{a.name}_{field}_{skip}'
            cfg.savepred=True
            cfg.eval=0
            d=copy(dev)
            d.sub=dev.sub[rows]
            d.cases_active=[dev.cases_active[i] for i in rows]
            path=f'runs/{cfg.name}/artifacts/{model_key(key)}/k{cfg.k}/pred.npy'
            if not os.path.exists(path):
                ds.restrict(inds)
                train(ds,tail,d,cfg)
                gc.collect()
            chosen[rows]=np.load(path)
            summary.append(dict(held=skip,n_worlds=len(inds),n_cases=len(rows)))
            print(timestr(),summary[-1])
        assert np.isfinite(chosen).all()
        out=score_artifact(dev.cases_active,chosen)
        out['folds']=summary
        print(timestr(),field,'POOLED',out['S'],out['F_single'],out['F_joint'],out['C'])
        dest=f'runs/cv_{a.name}_{key}_{field}'
        with open(dest+'.json','w') as f:json.dump(out,f,indent=1)
        np.save(dest+'.npy',chosen)
if __name__=='__main__':
    key,source,budget,name=sys.argv[1:5]
    cfg=json.load(open(f'runs/{source}/artifacts/{model_key(key)}/k{budget}/fit.json'))['config']
    a=parser().parse_args([key])
    a=argparse.Namespace(**(vars(a)|cfg))
    a.name=name
    cv(a,sys.argv[5] if len(sys.argv)>5 else 'matched_size,domain,template_family')
