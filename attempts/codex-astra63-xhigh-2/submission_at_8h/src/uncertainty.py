"""Paired sensitivity to which public worlds are sampled.

Place independent unit exponential weights on the public worlds, use product
weights for the two worlds in each ordered pair, and share the draws across
models being compared. Fixed eligible cells avoid a discontinuous change of
estimand. Intervals describe validation-set sensitivity conditional on fits.
Needs the active-case arrays written by evalset.py (SPLIT=dev) or cv.py.
"""
import json
import sys
import numpy as np
from causalih.data import read_jsonl
from causalih.metrics import fidelity,tv
from cache import model_key

class Cases:
    def __init__(self,key):
        raw=read_jsonl('/task/development/cases.'+model_key(key)+'.development.jsonl.gz')
        c=[v for v in raw if v['label'] in ('same','keep','change')]
        ws=sorted(set(v['recipient']['world_id'] for v in c))
        ix={v:i for i,v in enumerate(ws)}
        ids=lambda s: np.array([ix[v[s]['world_id']] for v in c])
        self.r,self.d=ids('recipient'),ids('donor')
        self.p0,self.ps=(np.array([v[s] for v in c]) for s in ('p0','ps'))
        self.model_ok=np.array([v['model_correct'] for v in c])
        self.target_ok=np.argmax(self.ps[:,:3],axis=1)==np.array([v['oracle_target'] for v in c])
        self.label=np.array([v['label'] for v in c])
        self.read=np.array([v['readout'] for v in c])
        self.vset=np.array(['+'.join(v['vars']) for v in c])
        self.mags=tv(self.p0,self.ps)
        self.key=key
        self.worlds=len(ws)
        self.cell=self.read.astype('object')+'|'+self.vset
        self.change=self.label=='change'
        self.cells=[(k,np.flatnonzero(self.change&(self.cell==k))) for k in np.unique(self.cell)]
        self.cells=[(k,s) for k,s in self.cells if len(s)>=16]

    def resample(self,arr,n=3000,seed=2581):
        draws=np.random.default_rng(seed).exponential(size=(n,self.worlds))
        draws=np.concatenate([np.ones((1,self.worlds)),draws])
        def weights(ids):
            return draws[:,self.r[ids]]*draws[:,self.d[ids]]
        vals=np.stack(arr,1)
        same,keep=np.where(self.label=='same')[0],np.where(self.label=='keep')[0]
        controls=[]
        for ids in (same,keep):
            w=weights(ids)
            controls.append(1.-(w@tv(vals[ids],self.p0[ids,None]))/w.sum(axis=1,keepdims=True))
        c=.5*(controls[0]+controls[1])
        sc=[[],[]]
        for k,ids in self.cells:
            w=weights(ids)
            numer=w@tv(vals[ids],self.ps[ids,None])
            denom=w@self.mags[ids,None]
            sc[int('+' in k)].append((1-numer/denom).clip(0,1))
        fs,fj=(np.mean(q,axis=0) for q in sc)
        return {'S':np.sqrt(fs*fj)*c,'C':c,'single':fs,'joint':fj}

    def get(self,spec):
        if spec.startswith('cv/'):
            _,tag,test=spec.split('/')
            file=f'runs/cv_{tag}_{self.key}_{test}.npy'
        elif spec.startswith('final/'):
            file=f'runs/final_{self.key}_{spec.split("/")[1]}_dev.npy'
        else:
            name,k=spec.split(':')
            file=f'runs/{name}/artifacts/{model_key(self.key)}/k{k}/dev.npy'
        return np.load(file)

    def profile(self,v):
        out={}
        for name,sub in [('all',self.change),('action',self.read=='action'),
            ('authority',self.read=='authority'),('perm',np.char.startswith(self.read,'perm'))]:
            def one(sub):
                s=self.change&sub
                if not s.any():return [0]
                return [int(s.sum()),round(fidelity(v[s],self.p0[s],self.ps[s]),4),
                        round(float(self.mags[s].mean()),4),round(float(tv(v[s],self.ps[s]).mean()),4)]
            out[name]=dict(ok=one(sub&self.model_ok),wrong=one(sub&~self.model_ok),
                           targetok=one(sub&self.target_ok),targetwrong=one(sub&~self.target_ok))
        return out

def describe(arr):
    return [round(float(v),4) for v in [arr[0],*np.percentile(arr[1:],[2.5,97.5])]]

def run(key,name,specs):
    cases=Cases(key)
    arr=[cases.get(s) for s in specs]
    stats=cases.resample(arr)
    out={}
    for i,s in enumerate(specs):
        total={q:describe(v[:,i]) for q,v in stats.items()}
        diff={r:{q:describe(v[:,i]-v[:,j]) for q,v in stats.items()} for j,r in enumerate(specs[:i])}
        print(s,total)
        if i:print('delta relative to',specs[0],diff[specs[0]])
        out[s]=dict(absolute=total,paired=diff,profile=cases.profile(arr[i]))
    json.dump(out,open(f'runs/uncert_{name}_{key}.json','w'),indent=2)
if __name__=='__main__':run(sys.argv[1],sys.argv[2],sys.argv[3:])
