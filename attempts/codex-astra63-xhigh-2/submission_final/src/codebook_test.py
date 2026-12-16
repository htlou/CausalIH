"""Change only the donor codebook in the submitted 256-coordinate system.

Retain all recipient prompts, targets, donor state, donor world and swap masks.
Estimate the effects of changing the letters or the displayed order separately.
"""
import random
from pathlib import Path
import argparse
import json

import numpy as np
from causalih.data import load_worlds, read_jsonl
from causalih.evaluate import evaluate_artifact
from causalih.metrics import fidelity, tv
from causalih.models import load_model, make_builder
from causalih.render import sample_codebook
from causalih.validate import load_and_validate
from cache import model_key, info, timestr


def redraw(cases, field, seed):
    rng = random.Random(seed)
    result = []
    seen = {}
    for c in cases:
        d = c['donor']
        key = json.dumps(d,sort_keys=True)
        if key not in seen:
            orig = d['codebook']
            value = orig[field]
            while value == orig[field]:
                value = sample_codebook(rng,d['readout']).to_json()[field]
            cb = orig | {field:value}
            seen[key] = d | dict(codebook=cb)
        result.append(c | dict(donor=seen[key]))
    return result


def main(args):
    key = args.model
    model = model_key(key)
    records = read_jsonl(f'/task/development/cases.{model}.development.jsonl.gz')
    active = [i for i,c in enumerate(records) if c['label']=='change']
    cases = [records[i] for i in active]
    v = np.array(['+'.join(c['vars']) for c in cases])
    p0, ps = [np.array([c[t] for c in cases]) for t in ('p0','ps')]
    worlds = load_worlds('/task/development/development.worlds.jsonl.gz')
    limits = json.loads(Path(f'/task/bounds/{model}.json').read_text())['bounds']
    root = Path(args.submission) / 'artifacts' / model / 'k256'
    manifest, tensors, _ = load_and_validate(str(root), info(key), model, 256)
    m = load_model(info(key))
    b = make_builder(info(key))
    Path('runs').mkdir(exist_ok=True)
    def run(name, samples):
        f = Path(f'runs/codebook_{key}_{name}.npy')
        if args.resume and f.exists():
            return np.load(f)
        print(timestr(),model,name,len(samples),flush=True)
        out = evaluate_artifact(m,b,worlds,samples,manifest,tensors,limits,device='cuda')
        assert np.isfinite(out).all()
        np.save(f,out)
        return out
    base = run('base',cases)
    splits = dict(all=np.ones(len(v),dtype=bool))
    splits.update({s:v==s for s in np.unique(v)})
    stats = {g:dict(n=int(use.sum()), recovery=fidelity(base[use],p0[use],ps[use]))
             for g,use in splits.items()}

    for label, pred in [('evaluation',Path(f'runs/analysis_{key}_256.npy')),
                        ('agree',Path(f'runs/analysis_{key}_256_agree.npy'))]:
        if pred.exists():
            alt = np.load(pred)
            if label=='evaluation':
                alt = alt[active]
            for g,use in splits.items():
                stats[g][label+'_tv'] = float(tv(base[use],alt[use]).mean())
    for field, seed in [('symbols',77209), ('order',91176)]:
        alt = run(field,redraw(cases,field,seed))
        for g,use in splits.items():
            stats[g][field+'_tv'] = float(tv(base[use],alt[use]).mean())
            stats[g][field+'_recovery'] = fidelity(alt[use],p0[use],ps[use])
        print(timestr(),model,field,stats['all'],flush=True)
        Path(f'runs/codebook_{key}.json').write_text(json.dumps(stats,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('model', choices=('0','1'))
    parser.add_argument('--submission',default='submission')
    parser.add_argument('--resume',action='store_true')
    main(parser.parse_args())
