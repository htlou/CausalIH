"""Which end of an interchange is sensitive to presentation?
Cross the original with each of the two rewrites, one at a time.
Only the donor lookup key changes between conditions on a fixed recipient.
The production weights, scorer, renderer and intervention engine stay fixed.
"""
import json, os, sys, time
from collections import Counter

import numpy as np
import torch
from causalih.data import load_worlds
from causalih.evaluate import evaluate_artifact, score_artifact
from causalih.models import load_lock, load_model, make_builder, model_info
from causalih.validate import load_and_validate

from anchors import inspect
from paired import resampler
from prepare import cases
from stress_full import dataset


def matched_scores(original, rewritten, probs):
    # In this comparison the labels, cell counts, eligibility and pairing
    # are identical across all four corners. The behaviour targets can differ.
    keep = np.array([x['label'] == y['label'] and x['label'] in ('change','same','keep')
                     for x,y in zip(original, rewritten)])
    report = {}
    scores = {}
    for a,src in enumerate([original, rewritten]):
        cs = [c for c,take in zip(src,keep) if take]
        evaluate = resampler(cs, 2000)
        for b in [0,1]:
            pi = probs[a,b][keep]
            sc = score_artifact(cs, pi)
            assert np.isfinite(pi).all()
            boot = evaluate(pi)
            assert abs(boot[0]-sc['S']) < 1e-8
            scores[a,b] = boot
            report[str(a)+str(b)] = sc
    print('shared',Counter(c['label'] for c in cs),len(sc['cells']),'eligible cells')
    # Average the two contrasts that change each side, holding the other fixed.
    donor = ((scores[0,1]-scores[0,0])+(scores[1,1]-scores[1,0]))/2
    recipient = ((scores[1,0]-scores[0,0])+(scores[1,1]-scores[0,1]))/2
    for name, delta in [('donor',donor),('recipient',recipient),
                        ('interaction',scores[1,1]+scores[0,0]-scores[1,0]-scores[0,1])]:
        report[name] = [float(delta[0]), *np.quantile(delta[1:],[.025,.975]).tolist()]
    print('common cases', [round(scores[a,b][0],4) for a,b in sorted(scores)])
    for name in ('donor','recipient','interaction'):
        print(name, report[name])
    return report


@torch.no_grad()
def run(m, root, tests):
    torch.set_num_threads(5)
    info = model_info(load_lock(), m)
    builder = make_builder(info)
    model = load_model(info)
    path = f'{root}/artifacts/{m}/k64'
    man,ts,_ = load_and_validate(path,info,m,64)
    bounds = json.load(open(f'/task/bounds/{m}.json'))['bounds']
    original = cases(m)
    ws = load_worlds('/task/development/development.worlds.jsonl.gz')

    def predict(rec,don,cs,worlds,filename):
        if os.path.exists(filename):
            p = np.load(filename)
        else:
            p = evaluate_artifact(model,builder,worlds,cs,man,ts,bounds)
            np.save(filename,p)
        stats = score_artifact(cs,p)
        print(time.ctime(),m,rec,don,'all cases S',stats['S'],flush=True)
        return p

    base = predict('dev','dev',original,ws,f'results/cross_{m}_original.npy')
    inspect(m,[path],'dev')
    for test in tests:
        alt,rewritten = dataset(m,test)
        inspect(m,[path],test)
        result = {(0,0):base}
        result[1,1] = predict(test,test,rewritten,alt,f'results/full_{test}_{m}_k64.npy')
        for a,cases_a in enumerate([original,rewritten]):
            b = 1-a
            wr,wd = (alt,ws) if a else (ws,alt)
            prefix = 'donor/'
            worlds = dict(wr)
            worlds.update({prefix+key:value for key,value in wd.items()})
            assert len(worlds) == len(wr) + len(wd)
            # All prompt data including the donor's codebook are unchanged.
            # Prefixing only separates the two renderings in the lookup.
            mixed = [dict(c,donor=dict(c['donor'],world_id=prefix+c['donor']['world_id']))
                     for c in cases_a]
            result[a,b] = predict(test if a else 'dev',test if b else 'dev',mixed,worlds,
                                  f'results/cross_{m}_{test}_{a}{b}.npy')
        report = matched_scores(original,rewritten,result)
        json.dump(report,open(f'results/cross_{m}_{test}.json','w'),indent=2)


if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2], sys.argv[3:] or ['reserve','v'])
