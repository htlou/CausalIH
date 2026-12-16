"""Cross-fit transfer with a factorial design on group membership.

Use only pairs whose two groups differ. Always hold two groups out of fitting.
Rotate the held-out set across all pairs of groups. For each test pair average
its TV losses (not its predictions) among the fits in each membership condition.
"""
from itertools import combinations
from pathlib import Path
import sys
import json

import numpy as np
from causalih.data import load_worlds
from causalih.metrics import tv
from causalih.evaluate import score_artifact
from replay import Dev, Tail
from cache import timestr
from uncertainty import describe

CONDITIONS = ['neither', 'recipient', 'donor', 'both']


def score(cases, loss, draws=3000):
    read = np.array([c['readout'] for c in cases])
    var = np.array(['+'.join(c['vars']) for c in cases])
    labels = np.array([c['label'] for c in cases])
    p0, ps = [np.array([c[t] for c in cases]) for t in ('p0','ps')]
    mag = tv(p0, ps)
    worlds = sorted({c[s]['world_id'] for c in cases for s in ('recipient','donor')})
    ids = {w:i for i,w in enumerate(worlds)}
    r,d = [np.array([ids[c[s]['world_id']] for c in cases]) for s in ('recipient','donor')]
    w = np.random.default_rng(2581).exponential(size=(draws,len(worlds)))
    w = np.vstack((np.ones(len(worlds)),w))
    def weights(use):
        return w[:,r[use]] * w[:,d[use]]
    controls = []
    for label in ('same','keep'):
        use = labels == label
        x = weights(use)
        controls.append(1 - (x @ loss[use]) / x.sum(axis=1,keepdims=True))
    C = np.mean(controls,axis=0)
    F = [[],[]]
    for v in np.unique(var):
        for q in np.unique(read):
            use = (labels == 'change') & (read == q) & (var == v)
            if use.sum() < 16:
                continue
            x = weights(use)
            fidelity = 1 - (x @ loss[use]) / (x @ mag[use,None])
            F[int('+' in v)].append(fidelity.clip(0,1))
    fs, fj = [np.mean(v,axis=0) for v in F]
    S = C * np.sqrt(fs*fj)
    return dict(n=len(cases), n_cells=list(map(len,F)), C=C[0].tolist(),
                single=fs[0].tolist(), joint=fj[0].tolist(), S=S[0].tolist(),
                rec_minus_neither=describe(S[:,1]-S[:,0]),
                donor_minus_neither=describe(S[:,2]-S[:,0]),
                rec_minus_donor=describe(S[:,1]-S[:,2]),
                interaction=describe(S[:,3]-S[:,1]-S[:,2]+S[:,0]))


def run(key, dev, tail, tag, field, worlds):
    cases = dev.cases_active
    p0, ps = [np.array([c[t] for c in cases]) for t in ('p0','ps')]
    change = np.array([c['label']=='change' for c in cases])
    target = np.where(change[:,None],ps,p0)
    rec, donor = [np.array([worlds[c[role]['world_id']][field] for c in cases])
                  for role in ('recipient','donor')]
    use = rec != donor
    indices = np.flatnonzero(use)
    errors = np.zeros((len(cases),4))
    counts = np.zeros_like(errors)
    rows = np.arange(len(cases))
    for held in combinations(np.unique(rec),2):
        run = tag + '_' + field + '_' + '-'.join(held)
        path = Path(f'runs/roles_{key}_{run}.npy')
        if not path.exists():
            print(timestr(),run,flush=True)
            dev.ev(tail,dev.sites('runs/'+run,16),save=str(path))
        pi = np.load(path)
        slot = np.isin(rec,held).astype(int) + 2*np.isin(donor,held).astype(int)
        errors[rows,slot] += tv(pi, target)
        counts[rows,slot] += 1
    assert (counts[use] == counts[indices[0]]).all() and (counts[use] > 0).all()
    loss = errors[use] / counts[use]
    # Compare the 'both' column to the original two-group exclusion models.
    original = np.load(f'runs/cv_{tag}_{key}_{field}.npy')
    subset = [cases[i] for i in indices]
    check = score_artifact(subset, original[use])['S']
    summary = score(subset, loss)
    summary['original_crossfit_subset_S'] = check
    summary['conditions'] = CONDITIONS
    summary['fits_per_pair'] = counts[indices[0]].tolist()
    print(timestr(),tag,field,summary,flush=True)
    assert abs(summary['S'][-1] - check) < .005
    return summary


if __name__ == '__main__':
    key = sys.argv[1]
    first = 22 if key=='0' else 15
    tail = Tail(key,first)
    dev = Dev(key,first)
    worlds = load_worlds('/task/development/development.worlds.jsonl.gz')
    results = {}
    for field, tag in [('template_family','check'),('domain','check'),
                       ('template_family','fact'), ('template_family','silu')]:
        results[tag+'_'+field] = run(key,dev,tail,tag,field,worlds)
        Path(f'runs/role_transfer_{key}.json').write_text(json.dumps(results,indent=2))
