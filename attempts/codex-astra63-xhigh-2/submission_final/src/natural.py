"""A matched alternative objective for the same early features.

Refit only the final synthesis matrix at each site by regression on the true
within-world activation differences. Keep the sign, context, positions and
rest of the networks fixed. Compare to end-to-end behavior optimization.
"""
from early import data,test
from branch import spec
from authority import *
from artifact import write
from causalih.evaluate import resolve_plans
from torch.nn.functional import cosine_similarity

@torch.no_grad()
def make(key,name):
    ma,ts=spec(key,name)
    bounds=json.load(open('/task/bounds/'+model_key(key)+'.json'))['bounds']
    plans,_=resolve_plans(ma,ts,bounds,'cuda')
    params={k:dict(ts) for k in ['regress','equalnorm','midpoint']}
    stats={}
    for j,p in enumerate(plans):
        hidx=hlayers(key).index(p.layer)
        x=[]
        for t in ['disc','aug2']:
            h=load_file(prefix(key,t+'_probe.st'))['x'][:,hidx]
            x.extend([h[:512],h[1024:]])
        x=torch.cat(x).cuda().float()
        y=x[torch.arange(len(x),device='cuda')^1]-x
        z=p.codec.encode(x)
        # Match delta on the clean trajectory with ideal opposite donor, no context swap.
        d=(-(1.-2.*(torch.arange(len(x),device='cuda')%2))-z[:,0])[:,None]
        phi=torch.cat([d,d*z[:,1:]],1)
        op=ma['codecs'][ma['sites'][j]['codec']]['decoder'][-1]
        assert op['op']=='linear'
        label=op['weight']
        orig=ts[label].cuda()
        C=phi.T@phi
        fit=torch.linalg.solve(C+.001*C.trace()/len(C)*torch.eye(len(C),device='cuda'),phi.T@y).T
        scale=lambda W:(phi@W.T).norm(dim=-1).median()
        matched=fit*(scale(orig)/scale(fit))
        comparison=dict(regress=fit,equalnorm=matched,midpoint=.5*(matched+orig))
        for k,W in comparison.items():params[k][label]=W
        stats[p.layer]={k:(float(scale(W)),float(cosine_similarity(phi@W.T,y).mean()))
                        for k,W in {**comparison,'learned':orig}.items()}
    print('discovery fit, unclipped (median norm, mean cosine)',stats)
    return {name+'_'+k:write(ma,t,'runs/'+name+'_'+k) for k,t in params.items()},[p.layer for p in plans]

if __name__=='__main__':
    torch.set_num_threads(5)
    key,name=sys.argv[1:3]
    paths,layers=make(key,name)
    model=load_model(info(key))
    cache,render=data(key,make_builder(info(key)),['disc'])
    for nm,path in paths.items():
        print(timestr(),nm)
        test(model,key,layers,path,cache,render)
