"""Composition in cases in which removing either factor would affect the
clean counterfactual. Compare with an additive extrapolation from the two
true individual flips. These diagnostics are computed after training."""
import sys,os,numpy as np
from prepare import cases
from causalih.metrics import tv,fidelity
from causalih.evaluate import score_artifact

def cohorts(cs):
    key=lambda c:(c['recipient']['world_id'],c['readout'])
    singles={(key(c),c['vars'][0]):c for c in cs if len(c['vars'])==1 and c['kind']=='swap'}
    j=np.array([i for i,c in enumerate(cs) if c['label']=='change' and len(c['vars'])==2])
    x=np.array([cs[i]['p0'] for i in j])
    y=np.array([cs[i]['ps'] for i in j])
    each=np.array([[singles[key(cs[i]),v]['ps'] for v in cs[i]['vars']] for i in j])
    need=((each[:,:,-1]<=.5)&(tv(y[:,None],each)>=.25)).all(1)
    # Sum the two effects in the simplex, truncating negative probabilities.
    extrap=(each.sum(1)-x).clip(min=0)
    extrap/=extrap.sum(1,keepdims=True)
    action=np.array([cs[i]['readout']=='action' for i in j])
    hard=need&action
    print('all joints, both needed, action subset',len(j),int(need.sum()),int(hard.sum()))
    def diagnostic(p):
        return ' '.join('%.3f'%fidelity(p[t],x[t],y[t]) for t in [np.ones(len(j),dtype=bool),need,hard])
    print('paired true effects',diagnostic(extrap))
    def report(pi):
        return diagnostic(pi[j])
    return report

def run(m,paths):
    cs=cases(m);report=cohorts(cs)
    for dr in paths:
        pth=dr if dr.endswith('.npy') else 'results/'+dr+'/'+m+'/k16/p.npy'
        if not os.path.exists(pth):continue
        p=np.load(pth)
        s=score_artifact(cs,p)
        print(m,dr,'single joint C S',*('%.3f'%s[k] for k in ['F_single','F_joint','C','S']),'pooled',report(p))
if __name__=='__main__':run(sys.argv[1],sys.argv[2:] or ['ablaux2l','singleaux2l','ablaux2','singleaux2','varyres','regres'])
