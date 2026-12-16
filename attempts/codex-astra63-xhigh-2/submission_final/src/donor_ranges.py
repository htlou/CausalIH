"""Paired world reweighting for the donor controls in the full k=256 runs."""
import json
from pathlib import Path
import sys
import numpy as np
from causalih.data import read_jsonl
from causalih.metrics import tv
from cache import model_key
from uncertainty import describe


def run(key):
    raw = read_jsonl('/task/development/cases.' + model_key(key) + '.development.jsonl.gz')
    active = np.array([i for i,c in enumerate(raw) if c['label']=='change'])
    cases = [raw[i] for i in active]
    worlds = sorted({c[r]['world_id'] for c in cases for r in ('recipient','donor')})
    ids = {w:i for i,w in enumerate(worlds)}
    r,d = [np.array([ids[c[role]['world_id']] for c in cases]) for role in ('recipient','donor')]
    p0, ps = [np.array([c[u] for c in cases]) for u in ('p0','ps')]
    v = np.array(['+'.join(c['vars']) for c in cases])
    w = np.random.default_rng(2581).exponential(size=(3000,len(worlds)))
    w = np.vstack((np.ones(len(worlds)),w))
    pi = np.load(f'runs/analysis_{key}_256.npy')[active]
    agree = np.load(f'runs/analysis_{key}_256_agree.npy')
    base, symbols, order = [np.load(f'runs/codebook_{key}_{mode}.npy') for mode in ('base','symbols','order')]
    outcomes = np.stack([tv(pi,ps),tv(agree,ps),tv(p0,ps),tv(base,agree),tv(base,symbols),tv(base,order)],1)
    result = {}
    for s in np.unique(v):
        use = v==s
        weights = w[:,r[use]] * w[:,d[use]]
        error, same_error, effect, bit, letters, permutation = ((weights @ outcomes[use]) /
            weights.sum(1,keepdims=True)).T
        drop = (1-error/effect).clip(0,1) - (1-same_error/effect).clip(0,1)
        entry = dict(recovery_drop=describe(drop), bit_tv=describe(bit), symbols_tv=describe(letters),
            order_tv=describe(permutation), bit_minus_symbols=describe(bit-letters),
            bit_minus_order=describe(bit-permutation))
        result[s] = entry
        print(key,s,entry)
    Path(f'runs/donor_ranges_{key}.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    run(sys.argv[1])
