"""Compare recovery on normative model successes and errors on public changes.

We hold the matched population fixed and resample the observations used to
estimate within-stratum averages. This is a sensitivity range conditional on
the original fits and choice of population, not a split-level prediction.
"""
from pathlib import Path
import argparse
from collections import defaultdict
import json
import numpy as np
from causalih.data import read_jsonl
from causalih.metrics import tv
from cache import model_key
from uncertainty import describe


def estimate(raw, active, probabilities, n):
    cases = [raw[i] for i in active]
    p0, ps = [np.array([c[name] for c in cases]) for name in ('p0','ps')]
    original = np.array([c['model_correct'] for c in cases])
    counterfactual = ps[:,:3].argmax(1) == np.array([c['oracle_target'] for c in cases])
    mag = tv(p0, ps)
    residual = tv(probabilities, ps[:,None,:])
    data = np.column_stack((mag, residual))
    worlds = sorted({c[r]['world_id'] for r in ['recipient','donor'] for c in cases})
    ix = {w:i for i,w in enumerate(worlds)}
    ids = [np.array([ix[c[r]['world_id']] for c in cases]) for r in ('recipient','donor')]
    draws = np.random.default_rng(2581).exponential(size=(n,len(ix)))
    weights = np.vstack((np.ones(len(cases)), draws[:,ids[0]] * draws[:,ids[1]]))

    def population(label, method, action=False):
        strata = defaultdict(list)
        for i,c in enumerate(cases):
            if action and c['readout'] != 'action':
                continue
            key = (tuple(c['vars']), c['readout'])
            if method == 'magnitude':
                key += (np.searchsorted([.4,.55,.7,.85,.95], mag[i]),)
            if method == 'raw':
                key = ()
            strata[key].append(i)
        result = np.zeros((2, n+1, data.shape[1]))
        totals = np.zeros(2, dtype=int)
        cells, population_weight = 0, 0
        for rows in strata.values():
            split = (np.array(rows)[label[rows]],np.array(rows)[~label[rows]])
            count = min(map(len, split))
            if count < 3:
                continue
            population_weight += count
            cells += 1
            for j, sub in enumerate(split):
                w = weights[:,sub]
                result[j] += count * (w @ data[sub]) / w.sum(axis=1,keepdims=True)
                totals[j] += len(sub)
        result /= population_weight
        f = (1 - result[:,:,1:] / result[:,:,:1]).clip(0,1)
        return dict(groups=cells, counts=totals.tolist(), matched_weight=population_weight,
                    mean_effect=result[:,0,0].tolist(), mean_residual=result[:,0,1:].tolist(),
                    fidelity=f[:,0].tolist(),
                    paired_range=[describe(gap) for gap in (f[0]-f[1]).T])

    out = {}
    for name, label in [('recipient',original), ('target',counterfactual)]:
        for method in ['raw','cell','magnitude']:
            out[name+'_'+method] = population(label, method)
        out[name+'_action'] = population(label,'magnitude',action=True)
    return out


def main(args):
    key = args.model
    raw = read_jsonl(f'/task/development/cases.{model_key(key)}.development.jsonl.gz')
    active = np.array([i for i,c in enumerate(raw) if c['label']=='change'])
    prob = np.stack([np.load(f'runs/analysis_{key}_{k}.npy')[active] for k in args.budgets],1)
    report = estimate(raw, active, prob, args.draws)
    for j,k in enumerate(args.budgets):
        check = json.loads(Path(f'runs/analysis_{key}_{k}_match.json').read_text())
        for name in ('recipient','target'):
            for cond, split in [('magnitude','all'), ('action','action')]:
                actual = np.array(report[name+'_'+cond]['fidelity'])[:,j]
                reference = check[split+'_'+name]['fidelity']
                assert np.allclose(actual, reference)
    for name, v in report.items():
        print(name, v['counts'], 'gap', v['paired_range'][-1])
    report['budgets'] = args.budgets
    report['draws'] = args.draws
    Path(f'runs/contrasts_{key}.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('model', choices=('0','1'))
    p.add_argument('--draws', type=int, default=3000)
    p.add_argument('--budgets', type=int, nargs='+', default=[4,16,64,256])
    main(p.parse_args())
