"""Disaggregate the cross-fitted development predictions. Only originally active cases enter."""
import numpy as np
import sys
from cache import dev_specs
from causalih.data import load_worlds
from causalih.evaluate import score_artifact
from causalih.metrics import tv,fidelity
ws=load_worlds('/task/development/development.worlds.jsonl.gz')
def report(key,tag):
    cases=[c for c in dev_specs(key)[0] if c['label'] in ('change','keep','same')]
    p0,ps=[np.array([c[k] for c in cases]) for k in ('p0','ps')]
    ch=np.array([c['label']=='change' for c in cases])
    for field in ['template_family','domain']:
        pc=np.load(f'runs/cv_{tag}_{key}_{field}.npy')
        control='matched_size' if field=='domain' else 'matched_family'
        base=np.load(f'runs/cv_{tag}_{key}_{control}.npy')
        print(key,field)
        for role in ('recipient','donor'):
            labels=np.array([ws[c[role]['world_id']][field] for c in cases])
            for label in sorted(set(labels)):
                sub=labels==label
                sel=sub&ch
                print(role,label,sel.sum(),*[round(z,3) for pi in [base,pc] for z in (fidelity(pi[sel],p0[sel],ps[sel]),1.-tv(pi[sub&~ch],p0[sub&~ch]).mean())])
if __name__=='__main__':
    for key in '01':report(key,sys.argv[1] if len(sys.argv)>1 else 'check')
