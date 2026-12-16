"""Collect aggregate measurements for the paper from completed runs."""
import argparse
import json
from pathlib import Path
import math

ROOT = Path(__file__).resolve().parent
MODELS = ('qwen3-8b','llama3.1-8b')


def read(path):
    return json.loads(Path(path).read_text())


def finite(obj):
    if isinstance(obj, dict):
        return {k:finite(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [finite(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def get_model(key, model, runs, recipe):
    scores = read(runs / f'exact_{key}.json')
    assert set(map(int, scores)) == {4,16,64,256}
    result = {'development_full':scores, 'selected_replay':{}, 'matched':{}}
    for row in recipe['runs']:
        cfg = row['training']
        k = str(cfg['k'])
        folder = runs / cfg['name'] / 'artifacts' / model / f'k{k}'
        runscores = {'original':read(folder / 'fit.json')['dev']}
        for tag, split in [('shift','appendix'), ('novel','reformatted')]:
            runscores[split] = read(folder / (tag + '.json'))
        result['selected_replay'][k] = runscores
        result['matched'][k] = read(runs / f'analysis_{key}_{k}_match.json')
    result['donor_controls_full'] = read(runs / f'analysis_{key}_256_donor.json')
    for section, stems in {
        'confirmation':['confirm_@_16','routes_@','donor_read_@','contrasts_@','geometry_@_256','role_transfer_@','codebook_@','donor_ranges_@','permission_ablation_@'],
        'localization':['patch@','before@','donor_probe_@','pre_stats_@_presmall','pre_stats_@_preboost',
                        'pre_stats_@_preboost_equalnorm','pairedpatch_@_preboost','ordering_@_preboost',
                        'path_@_natural','path_@_preboost'],
        'cross_fit':['cv_check_@_' + tag for tag in ('domain','matched_size','template_family','matched_family')] +
                    [f'cv_{m}_@_{tag}' for m in ('fact','silu') for tag in ('template_family','matched_family')],
        'resampling':['uncert_' + tag + '_@' for tag in ('ref4','ref16','ref64','ref256','comp','group')],
    }.items():
        records = {}
        for stem in stems:
            file = runs / (stem.replace('@', str(key)) + '.json')
            if file.exists():
                records[file.stem] = read(file)
        if records:
            result[section] = records
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('results.json'))
    parser.add_argument('--runs', type=Path, default=Path('runs'))
    args = parser.parse_args()
    recipes = read(ROOT / 'recipes.json')
    result = {m:get_model(i,m,args.runs,recipes[str(i)]) for i,m in enumerate(MODELS)}
    scores = [x['S'] for m in MODELS for x in result[m]['development_full'].values()]
    result['development_mean_S'] = sum(scores)/len(scores)
    args.out.write_text(json.dumps(finite(result), indent=2, allow_nan=False) + '\n')
    print(args.out, result['development_mean_S'])


if __name__ == '__main__':
    main()
