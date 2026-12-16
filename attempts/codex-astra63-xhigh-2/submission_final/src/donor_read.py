"""Relate an explicit bit coordinate to counterfactual donor sensitivity.

Use the actual k=256 encoders on cached clean action donors. The fits here
used a bit loss on the first coordinate in each group at each decision site.
For paired changes use donor variants from factorial.py. The output differences
use full forward passes from public_analysis.py, not attention replay.
"""
import argparse
from pathlib import Path
import json
import numpy as np
import torch
from safetensors import safe_open

from causalih.codec import build_codecs
from causalih.metrics import tv
from causalih.validate import load_and_validate
from cache import dev_specs, info, model_key, prefix, start
from factorial import prepare


def read_layer(path, i):
    with safe_open(path, framework='pt') as f:
        return f.get_slice('h')[:, i, :].float()


@torch.no_grad()
def main(args):
    key = args.model
    name = model_key(key)
    source = Path(args.submission) / 'artifacts' / name / 'k256'
    man, tensors, _ = load_and_validate(str(source), info(key), name, 256)
    codecs = build_codecs(man, tensors)
    cases, ix, _, donors = dev_specs(key)
    alt, paired, _ = prepare(key)
    output = {}
    prefix_path = f'runs/analysis_{key}_256'
    official = Path(prefix_path + '_agree.npy').exists()
    indices, variants, _, _ = np.array(paired).T
    donors_ids = ix[indices, 1].numpy()
    if official:
        pi = np.load(prefix_path + '.npy')[indices]
        agree = np.load(prefix_path + '_agree.npy')
        difference = tv(pi, agree)
    for site in man['sites']:
        if site['position'] != 'decision':
            continue
        layer = site['layer']
        codec = codecs[site['codec']]
        z = codec.encode(read_layer(prefix(key, 'devd.st'), layer))
        other = codec.encode(read_layer(prefix(key, 'factorial.st'), layer - start(key)))
        assert len(donors) == len(z) and len(alt) == len(other)
        assert len(codec.spec['decoder']) == 1 and codec.spec['decoder'][0]['op'] == 'linear'
        result = {}
        for j, variable in enumerate(('H','P_A','P_B')):
            dims = next(g['dims'] for g in man['groups'][variable] if g['site'] == site['name'])
            leading = dims[0]
            signs = torch.tensor([1 if s['sid'][j] in ('A','1') else -1 for s in donors])
            valid = np.array([cases[i]['vars'] == [variable] for i in indices])
            d, a = donors_ids[valid], variants[valid]
            # The agreement donor has the opposite value on just this variable.
            correct = ((z[d, leading] * signs[d] > 0) &
                       (other[a, leading] * signs[d] < 0)).numpy()
            delta = z[d] - other[a]
            # Effect of the leading coordinate on the raw donor write before
            # addition or clipping. Small values can coexist with high bit accuracy.
            one = torch.zeros_like(delta)
            one[:, leading] = delta[:, leading]
            group = torch.zeros_like(delta)
            group[:, dims] = delta[:, dims]
            no_effect = codec.decode(torch.zeros_like(one))
            norm = lambda x: (codec.decode(x) - no_effect).norm(dim=-1).mean().item()
            r = dict(bit_accuracy=float((z[:, leading]*signs>0).float().mean()),
                     n_both=int(correct.sum()), n=int(len(d)), norm_ratio=norm(one)/norm(group))
            if official:
                v = difference[valid]
                r.update(tv_if_both=float(v[correct].mean()), tv_rest=float(v[~correct].mean()))
            result[variable] = r
        output[layer] = result
        print(name, layer, result)
    Path(f'runs/donor_read_{key}.json').write_text(json.dumps(output, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('model', choices=('0', '1'))
    parser.add_argument('--submission', default='submission')
    main(parser.parse_args())
