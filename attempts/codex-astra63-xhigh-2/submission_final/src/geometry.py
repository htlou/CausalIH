"""Local and cumulative activation fidelity on public changes.

Observe the outputs of transformer blocks before the intervention hooks fire.
The observation hooks return None. Use the supplied intervention function to
perform the full forward pass, including re-encoding after earlier writes.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from causalih.data import load_worlds, read_jsonl
from causalih.evaluate import PromptCache, _batches, _pad_id, resolve_plans
from causalih.intervene import _hooks, _hs, capture, collate, interchange_dist
from causalih.metrics import tv, fidelity
from causalih.models import make_builder, load_model
from causalih.validate import load_and_validate
from cache import info, model_key, timestr


def compare(move, true):
    norm = true.norm(dim=-1)
    size = move.norm(dim=-1)
    cosine = F.cosine_similarity(move, true)
    # A zero intervention contributes zero cosine. Zero natural displacements
    # are marked separately so their norm ratio need not be defined.
    return torch.stack((cosine, size, norm), 1).cpu().numpy()


def summarize(values):
    cos, size, norm = values.T
    ok = norm > 0
    if not ok.any():
        return dict(n=0)
    ratio = size[ok] / norm[ok]
    return dict(n=int(ok.sum()), cos=float(cos[ok].mean()),
                median_ratio=float(np.median(ratio)), mean_ratio=float(ratio.mean()),
                zero=float(np.mean(size[ok] == 0)), size=float(size[ok].mean()),
                natural_size=float(norm[ok].mean()))


@torch.no_grad()
def run(args):
    key, k = args.model, args.budget
    name = model_key(key)
    device = 'cuda'
    cases = read_jsonl(f'/task/development/cases.{name}.development.jsonl.gz')
    keep = [i for i,c in enumerate(cases) if c['label']=='change']
    cases = [cases[i] for i in keep]
    worlds = load_worlds('/task/development/development.worlds.jsonl.gz')
    bounds = json.loads(Path(f'/task/bounds/{name}.json').read_text())['bounds']
    root = str(Path(args.submission) / 'artifacts' / name / f'k{k}')
    man, t, _ = load_and_validate(root, info(key), name, k)
    plans, groups = resolve_plans(man, t, bounds, device)
    locs = [(p.layer, p.position) for p in plans]
    by_location = {loc:plan for loc, plan in zip(locs, plans)}
    latest = max(p.layer for p in plans)
    layers = info(key)['n_layers']
    locs += [(l,'decision') for l in sorted({latest+1, latest+2, latest+4, layers-1}) if l<layers]
    assert len(set(l for l,_ in locs)) == len(locs)
    model = load_model(info(key))
    builder = make_builder(info(key))
    cache = PromptCache(builder, worlds)
    ids, prompts = {}, []
    def register(prompt):
        p = cache.get(**prompt)
        if id(p) not in ids:
            ids[id(p)] = len(prompts)
            prompts.append(p)
        return ids[id(p)]

    rec, src, tgt = np.array([(register(c['recipient']), register(c['donor']),
        register(c['recipient'] | dict(sid=c['target_sid']))) for c in cases]).T
    def batches(ix):
        sizes = [len(prompts[i]) for i in ix]
        for rows in _batches(ix, sizes, 32000, args.bs):
            b = collate([prompts[ix[i]] for i in rows], _pad_id(builder), device)
            yield rows, b

    print(timestr(), name, 'clean prompts', len(prompts), 'changes', len(rec), flush=True)
    # Use identical recipient batches for clean and intervention passes.
    # Matching batch shapes avoids a spurious local displacement from rounding
    # alone, particularly at positions before the first active edit.
    def gather(ids, rows, points):
        batch = collate([prompts[ids[i]] for i in rows], _pad_id(builder), device)
        return capture(model, batch, points)

    masks = {}
    for plan in plans:
        mask = torch.zeros(len(rec), plan.codec.latent_dim, dtype=torch.bool)
        for row,c in enumerate(cases):
            for v in c['vars']:
                dims = groups.get(v, {}).get(plan.name, [])
                if dims:
                    mask[row,dims] = True
        masks[plan.name] = mask.to(device)

    stats = defaultdict(lambda:np.empty((len(rec),3)))
    probs = np.empty((len(rec),4))
    for j,(rows,b) in enumerate(batches(rec)):
        clean = capture(model, b, locs)
        true = gather(tgt, rows, locs)
        source = gather(src, rows, list(by_location))
        observed, donors, bits = {}, {}, {}
        def observer(loc):
            def collect(module, inputs, output):
                ar = torch.arange(len(rows),device=device)
                observed[loc] = _hs(output)[ar, b.sites[loc[1]]].clone()
            return collect
        for loc, plan in by_location.items():
            donors[plan.name] = plan.codec.encode(source[loc])
            bits[plan.name] = masks[plan.name][rows]
        with _hooks(model, {loc[0]:observer(loc) for loc in locs}):
            probs[rows] = interchange_dist(model, b, plans, donors, bits).cpu().numpy()
        for loc in locs:
            h = clean[loc]
            diff = true[loc] - h
            current = observed[loc].float()
            label = str(loc[0]) + '_' + loc[1]
            if loc in by_location:
                # Reconstruct the bounded increment for the local diagnostic.
                # It is not fed back to the model.
                p = by_location[loc]
                z = p.codec.encode(current)
                z2 = torch.where(bits[p.name], donors[p.name], z)
                delta = p.codec.decode(z2) - p.codec.decode(z)
                delta *= (p.bound / (delta.norm(dim=1, keepdim=True) + 1e-6)).clamp(max=1.)
                stats[label+'_local'][rows] = compare(delta,diff)
                stats[label+'_before'][rows] = compare(current-h,diff)
                current = (current + delta).to(observed[loc].dtype).float()
            stats[label+'_cumulative'][rows] = compare(current-h,diff)
        if j%40 == 0:
            print(timestr(),'interventions',j,flush=True)

    # Before the earliest write, the two recipient trajectories are identical.
    earliest = str(locs[0][0]) + '_' + locs[0][1] + '_before'
    assert stats[earliest][:,1].max() == 0
    v = np.array(['+'.join(c['vars']) for c in cases])
    ps, p0 = [np.array([c[k] for c in cases]) for k in ('ps','p0')]
    out = {}
    splits = {'all':np.ones(len(v),dtype=bool), 'permission_single':np.isin(v,['P_A','P_B']),
              'joint':np.char.find(v,'+') >= 0}
    splits.update({s:v==s for s in np.unique(v)})
    for group, subset in splits.items():
        out[group] = {label:summarize(arr[subset]) for label,arr in stats.items()}
        out[group]['recovery'] = fidelity(probs[subset],p0[subset],ps[subset])
    ref = Path(f'runs/analysis_{key}_{k}.npy')
    if ref.exists():
        out['mean_output_tv_vs_public_analysis'] = float(tv(probs, np.load(ref)[keep]).mean())
    Path('runs').mkdir(exist_ok=True)
    Path(f'runs/geometry_{key}_{k}.json').write_text(json.dumps(out,indent=2))
    print(timestr(),name,'done',out.get('mean_output_tv_vs_public_analysis'), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('model', choices=('0','1'))
    parser.add_argument('--budget', type=int, default=256)
    parser.add_argument('--submission',default='submission')
    parser.add_argument('--bs',type=int,default=48)
    run(parser.parse_args())
