"""Reproduce the selected runs in a fresh working directory.
See README.md for dependencies, optional analyses and data layout.
"""
import argparse,json,os,pathlib,subprocess,sys
from collections import defaultdict
src=pathlib.Path(__file__).resolve().parent
def configs(m):
    return json.load(open(src/'selection.json'))[m]
def call(script,*args):
    cmd=[sys.executable,'-u',str(src/script)]+list(map(str,args))
    print('running',*cmd,flush=True)
    subprocess.run(cmd,check=True)

def compact(m,n):
    # Keep every layer of d00 for probes and only the candidate layers
    # in the other training blocks. Hold no mapped file across replacement.
    from tail import read,start_layer
    from disk8 import names
    from extract import save
    import torch
    offset=start_layer(m)
    for name in names(n)[1:]:
        entry=read(m,name)
        if 'offset' in entry:continue
        path=f'cache/{m}/{name}.pt'
        entry['h']=entry['h'][:,offset:offset+11].contiguous()
        entry['offset']=offset
        save(entry,path+'.new')
        other=torch.load(path+'.new',mmap=True,weights_only=True)
        assert all(k=='offset' or torch.equal(v,other[k]) for k,v in entry.items())
        del entry,other
        os.replace(path+'.new',path)

def prepare(m):
    info=configs(m)
    n=max(c['aug'] for c in info['configs'].values())
    q=m.startswith('qwen')
    prog='extract.py' if q else 'stream.py'
    call('prepare.py',m)
    call(prog,m,'--bs',16 if q else 12)
    call('disk8.py',m,16,'--prune')
    compact(m,16)
    if n:
        call('augment.py',m,16)
        a=min(12,n)
        call(prog,m,'--bs',18 if q else 14,'--splits',*[f'a{i:02d}' for i in range(a)])
        call('disk8.py',m,16+a,'--prune')
        compact(m,16+a)
        if n>12:
            if n>16:call('reformat.py',m)
            if n>32:call('reletter.py',m)
            # During discovery, Llama used staged groups of eight layers
            # through b15, then full model prefill for the fourth pass.
            if not q:
                call('extend.py',m,min(48,16+n),'--staged')
            if q or n>32:
                call('extend.py',m,16+n)

def train(m):
    from fit import parser
    from sweep import sweep
    grouped=defaultdict(list)
    for name,d in configs(m)['configs'].items():
        a=parser().parse_args([m,name,'--ls',str(d['ls'][0])])
        vars(a).update(d)
        grouped[a.n,a.aug,a.cache].append(a)
    for group in grouped.values():
        sweep(group)
        import torch,gc
        gc.collect();torch.cuda.empty_cache()

def package(m,dest):
    from promote import promote
    from combine import combine
    import torch
    torch.set_num_threads(4)
    cfg=configs(m)
    for k,item in cfg['selection'].items():
        if item['combine']:
            out=f'{dest}/artifacts/{m}/k{k}'
            members=item['members']
            paths=[f"results/{tag}/{m}/k{cfg['configs'][tag]['k']}" for tag,w in members]
            combine(out,m,int(k),paths,[w for tag,w in members])
        else:
            name=item['members'][0][0]
            promote(m,name,cfg['configs'][name]['k'],[int(k)],root=dest)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('model',choices=['qwen3-8b','llama3.1-8b'])
    ap.add_argument('step',choices=['prepare','train','package','all'])
    ap.add_argument('--out',default='reproduced')
    a=ap.parse_args()
    os.makedirs('results',exist_ok=True)
    if a.step in ['prepare','all']:prepare(a.model)
    if a.step in ['train','all']:train(a.model)
    if a.step in ['package','all']:package(a.model,a.out)
