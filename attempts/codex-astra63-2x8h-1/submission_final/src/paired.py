"""Paired uncertainty diagnostics under recipient-world resampling. Hold the
list of eligible cells fixed. These intervals describe public-case variability,
conditional on trained weights and donors. They exclude run-to-run variation.
"""
import numpy as np,sys,os,glob,json
from causalih.metrics import tv
from prepare import cases
def resampler(cs,n=2000):
    world,wi=np.unique([c['recipient']['world_id'] for c in cs],return_inverse=True)
    rng=np.random.default_rng(302)
    rep=rng.multinomial(len(world),np.full(len(world),1/len(world)),size=n)
    rep=np.concatenate([np.ones((1,len(world))),rep],axis=0)
    y0=np.array([c['p0'] for c in cs])
    yt=np.array([c['ps'] for c in cs])
    cells=np.array(['+'.join(c['vars'])+'|'+c['readout'] if c['label']=='change' else c['label'] for c in cs])
    cells0,ni=np.unique(cells,return_counts=True)
    selected=[k for k,size in zip(cells0,ni) if '|' in k and size>=16]
    multi=np.array(['+' in k for k in selected])
    def collapse(z):
        return np.stack([np.bincount(wi,weights=z*(cells==k),minlength=len(world)) for k in selected+['same','keep']],axis=1)
    den=rep@collapse(np.where(np.isin(cells,['same','keep']),1.,tv(y0,yt)))
    def score(pi):
        err=np.where(np.isin(cells,['same','keep']),tv(y0,pi),tv(yt,pi))
        ratios=(1.-rep@collapse(err)/den.clip(min=1.e-6)).clip(0,1)
        f=ratios[:,:-2]
        return np.sqrt(f[:,multi].mean(1)*f[:,~multi].mean(1))*ratios[:,-2:].mean(1)
    return score
def compare(m):
    sc=resampler(cases(m));d={}
    for tag in ['abldasa','abllin','ablmlp','abllin2','ablmlp2','ablaux2l','ablaux2','ablaux4','ablcurve4','baseanch','addanch','basefour','addfour']:
        path=glob.glob('results/'+tag+'/'+m+'/k*/p.npy')[0]
        d[tag]=sc(np.load(path).astype(float))
        assert abs(d[tag][0]-json.load(open(os.path.join(os.path.dirname(path),'dev.json')))['S'])<1.e-6
    for a,b in [('ablmlp','abllin'),('ablmlp2','abllin2'),('ablaux2','ablaux2l'),('ablaux2','ablmlp2'),('ablcurve4','ablaux4'),('addfour','basefour')]:
        v=d[a]-d[b]
        print(m,a,b,*[round(z,4) for z in [v[0],*np.quantile(v[1:],[.025,.975])]])
if __name__=='__main__':
    for m in ['qwen3-8b','llama3.1-8b']:compare(m)
