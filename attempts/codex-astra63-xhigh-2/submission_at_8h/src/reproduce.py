"""Replay the selected fits from public data. Run from a new writable working directory.

The model argument is an index into cache.MODELS. Set CUDA_VISIBLE_DEVICES externally.
The small JSON file next to this script describes selected training runs and which
budget(s) each fit serves. Different GPUs or numerical kernels can change the result.
"""
import os, sys, json, argparse, subprocess, shlex
from pathlib import Path
from collections import defaultdict
from cache import model_key
from artifact import load_and_validate,info,write

ROOT=Path(__file__).resolve().parent

def run(args):
    key=args.model
    spec=json.loads((ROOT/'recipes.json').read_text())[key]
    todo=set(args.stages.split(','))
    Path('tmp').mkdir(exist_ok=True)
    def execute(script,*parts):
        command=[sys.executable,'-u',str(ROOT/script),key,*map(str,parts)]
        print(shlex.join(command),flush=True)
        if not args.dry:subprocess.run(command,check=True,env=os.environ.copy())
    groups=defaultdict(list)
    tags={'disc'}
    for run in spec['runs']:
        cfg=run['training']
        tag=cfg['tag']
        early=cfg.get('early','')
        tags.update(tag.split('+'))
        if early:tags.update(('aug2','aug1'))
        groups[tag,cfg['n'],early,cfg.get('thin',0)].append(cfg)
    if 'cache' in todo:
        execute('cache.py','--dev','--pre')
        for tag,seed in [('aug1',3400990),('aug2',1100000)]:
            if tag in tags:execute('cache.py','--tag',tag,'--seed',seed)
        execute('shift.py')
    if 'early' in todo and spec['early']:
        execute('authority.py')
        for seq in spec['early']:execute('early.py',*seq)
    for j,((tag,n,early,thin),configs) in enumerate(groups.items()):
        if early and 'branches' in todo:
            execute('branch.py',early,'--dev','--end',n,'--tags',tag)
        if 'fit' in todo:
            schedule=f'tmp/replay_{key}_{j}.json'
            with open(schedule,'w') as file:json.dump(configs,file,indent=2)
            execute('fit.py','--n',n,'--tag',tag,'--thin',thin,'--stream','--shift',
                '--sweep',schedule,*(['--early',early] if early else []))
    if 'export' in todo and not args.dry:
        m=model_key(key)
        for run in spec['runs']:
            c=run['training']
            name,k=c['name'],c['k']
            man,t,_=load_and_validate(f'runs/{name}/artifacts/{m}/k{k}',info(key),m,k)
            for cap in run['budgets']:
                print(write(man|{'budget':cap},t,'reproduced'))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=('0','1'))
    p.add_argument('--stages',default='cache,early,branches,fit,export')
    p.add_argument('--dry',action='store_true')
    run(p.parse_args())
