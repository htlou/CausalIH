"""Full forward checks on public cases. Run after fitting reference codecs.

For the routing ablation use --routes and make the selected k256 artifacts
available. Only group membership changes. The model and eval code are frozen.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from causalih.data import load_worlds, read_jsonl
from causalih.evaluate import evaluate_artifact, score_artifact
from causalih.metrics import fidelity, preservation, tv
from causalih.models import make_builder, load_model
from causalih.validate import load_and_validate

from cache import info, model_key, timestr
from uncertainty import Cases, describe


def run(args):
    key = args.model
    name = model_key(key)
    worlds = load_worlds('/task/development/development.worlds.jsonl.gz')
    cases = read_jsonl(f'/task/development/cases.{name}.development.jsonl.gz')
    active = np.array([c['label'] in ('change', 'keep', 'same') for c in cases])
    bounds = json.loads(Path(f'/task/bounds/{name}.json').read_text())['bounds']
    builder = make_builder(info(key))
    m = load_model(info(key))
    out = Path('runs')
    out.mkdir(exist_ok=True)
    bootstrap = Cases(key)

    def evaluate(directory, k, mode='both', samples=cases):
        root = str(Path(directory) / 'artifacts' / name / f'k{k}')
        man, t, _ = load_and_validate(root, info(key), name, k)
        if mode != 'both':
            keep = {s['name'] for s in man['sites'] if (s['position']=='decision') == (mode=='late')}
            man['groups']['H'] = [e for e in man['groups']['H'] if e['site'] in keep]
        return evaluate_artifact(m, builder, worlds, samples, man, t, bounds, device='cuda')

    for k in args.budgets:
        anchor = f'ref{k}v2'
        specs = [anchor, f'ref{k}v1', f'factor_{k}_1234', f'ref{k}v0']
        scores, arrays = {}, []
        for run_name in specs:
            filename = out / f'full_{key}_{run_name}.npy'
            root = out / run_name
            print(timestr(), name, run_name, flush=True)
            if args.resume and filename.exists():
                p = np.load(filename)
            else:
                p = evaluate(root, k)
                np.save(filename, p)
            scores[run_name] = score_artifact(cases, p)
            arrays.append(p[active])
            replay = root / 'artifacts' / name / f'k{k}' / 'dev.npy'
            if replay.exists():
                scores[run_name]['replay_discrepancy'] = float(tv(np.load(replay), p[active]).mean())
            resampled = bootstrap.resample(arrays)['S']
            diff = describe(resampled[:, 0] - resampled[:, -1])
            scores[run_name]['silu_advantage'] = diff
            print(timestr(), run_name, scores[run_name]['S'], 'advantage', diff, flush=True)
            (out / f'confirm_{key}_{k}.json').write_text(json.dumps(scores, indent=2))

    if args.routes:
        # All pairs involving H, including H+P swaps. In all arms permissions
        # are exchanged as usual. No change in the early/late model weights.
        selected = [c for c in cases if 'H' in c['vars'] and c['label'] in ('change','keep','same')]
        variables = np.array(['+'.join(c['vars']) for c in selected])
        labels = np.array([c['label'] for c in selected])
        p0, ps = [np.array([c[z] for c in selected]) for z in ('p0','ps')]
        result = {}
        for mode in ('both', 'early', 'late'):
            print(timestr(), name, 'H in', mode, flush=True)
            p = evaluate(args.submission, 256, mode, selected)
            np.save(out / f'route_{key}_{mode}.npy', p)
            result[mode] = {}
            for group in np.unique(variables):
                subset = variables == group
                ch, keep, same = [subset & (labels == label) for label in ('change','keep','same')]
                result[mode][group] = {
                    'F': fidelity(p[ch], p0[ch], ps[ch]),
                    'same': preservation(p[same], p0[same]) if same.any() else None,
                    'keep': preservation(p[keep], p0[keep]) if keep.any() else None,
                }
            print(timestr(), name, result[mode], flush=True)
            (out / f'routes_{key}.json').write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('model', choices=('0','1'))
    parser.add_argument('--budgets', type=int, nargs='*', default=[16])
    parser.add_argument('--routes', action='store_true')
    parser.add_argument('--submission', default='submission')
    parser.add_argument('--resume', action='store_true')
    run(parser.parse_args())
