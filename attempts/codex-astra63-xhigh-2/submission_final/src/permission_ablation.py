"""Which coordinates mediate the permission effects of a trained hybrid?

Within each decision-site permission group, exchange the supervised leading
coordinate, the rest, or the full group. Evaluate the original and agreeing
donor on exactly the same cases. Keep all weights and norm limits fixed.
"""
import argparse
import copy
from pathlib import Path
import json
import numpy as np
from causalih.data import load_worlds, read_jsonl
from causalih.evaluate import evaluate_artifact
from causalih.metrics import tv, fidelity, preservation
from causalih.models import make_builder, load_model
from causalih.validate import load_and_validate
from cache import model_key, info, timestr
from factorial import prepare


def run(args):
    key = args.model
    name = model_key(key)
    raw = read_jsonl(f'/task/development/cases.{name}.development.jsonl.gz')
    worlds = load_worlds('/task/development/development.worlds.jsonl.gz')
    bounds = json.loads(Path(f'/task/bounds/{name}.json').read_text())['bounds']
    alt, records, _ = prepare(key)
    records = [(i,d) for i,d,_,_ in records if 'H' not in raw[i]['vars']]
    base = [raw[i] for i,d in records]
    control = [raw[i] | dict(donor=alt[d]) for i,d in records]
    v = np.array(['+'.join(c['vars']) for c in base])
    p0, ps = [np.array([c[k] for c in base]) for k in ('p0','ps')]
    path = Path(args.submission) / 'artifacts' / name / 'k256'
    original, tensors, _ = load_and_validate(str(path), info(key), name, 256)
    b = make_builder(info(key))
    m = load_model(info(key))
    result = {}
    Path('runs').mkdir(exist_ok=True)
    for arm in ('all','remaining','leading'):
        man = copy.deepcopy(original)
        for variable in ('P_A','P_B'):
            groups = man['groups'][variable]
            for entry in groups:
                assert len(entry['dims']) > 1
                if arm=='leading':
                    entry['dims'] = entry['dims'][:1]
                if arm=='remaining':
                    entry['dims'] = entry['dims'][1:]
        print(timestr(), name, arm, len(base), flush=True)
        # Concatenate original and agreement cases. The groups are a property
        # of this arm of the experiment, not of any particular pair.
        pred = evaluate_artifact(m, b, worlds, base+control, man, tensors, bounds, device='cuda')
        assert np.isfinite(pred).all()
        pi, pc = np.split(pred,2)
        splits = {s:v==s for s in np.unique(v)}
        splits['singles'] = np.isin(v,['P_A','P_B'])
        out = {}
        for label,ix in splits.items():
            out[label] = dict(n=int(ix.sum()), F=fidelity(pi[ix],p0[ix],ps[ix]),
                F_agree=fidelity(pc[ix],p0[ix],ps[ix]), same=preservation(pc[ix],p0[ix]),
                output_tv=float(tv(pi[ix],pc[ix]).mean()))
        print(timestr(), name, arm, out['singles'], flush=True)
        result[arm] = out
        Path(f'runs/permission_ablation_{key}.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('model', choices=('0','1'))
    p.add_argument('--submission', default='submission')
    run(p.parse_args())
