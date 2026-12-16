"""Generate the discovery factorial design and the aligned dev inputs, using the public renderer."""
import random,os,sys,pickle,time
from causalih.models import make_builder,model_info,load_lock
from causalih.scm import ALL_SIDS,READOUTS,VARIABLES
from causalih.data import read_jsonl,load_worlds
from causalih.render import Codebook,sample_codebook

def cases(m):
    return read_jsonl('/task/development/cases.'+m+'.development.jsonl.gz')

def dev_index(cs):
    inds={};idx=[];specs=[]
    for kind in ['recipient','donor']:
        ids=[]
        for c in cs:
            spec=c[kind]
            key=(kind,spec['world_id'],spec['sid'],spec['readout'])
            if key not in inds:
                inds[key]=len(specs)
                specs.append(spec)
            assert spec==specs[inds[key]]
            ids.append(inds[key])
        idx.append(ids)
    return specs,idx

def save(obj,path):
    with open(path+'.tmp','wb') as f: pickle.dump(obj,f,protocol=5)
    os.replace(path+'.tmp',path)

def prepare(m):
    builder=make_builder(model_info(load_lock(),m))
    dev=load_worlds('/task/development/development.worlds.jsonl.gz')
    cs=cases(m)
    specs,idx=dev_index(cs)
    prompts=[[builder.build(dev[d['world_id']],d['sid'],d['readout'],Codebook.from_json(d['codebook']))] for d in specs]
    print(m,len(prompts),max(len(p[0]) for p in prompts))
    path=f'cache/{m}';os.makedirs(path,exist_ok=True)
    save(prompts,path+'/dev.inputs')
    worlds=load_worlds('/task/discovery/discovery.worlds.jsonl.gz')
    rng=random.Random(935)
    groups=[]
    for i,w in enumerate(worlds.values()):
        cbs=[sample_codebook(rng,r) for r in READOUTS]
        for sid in ALL_SIDS:
            group=[builder.build(w,sid,r,cb) for r,cb in zip(READOUTS,cbs)]
            groups.append(group)
        if (i+1)%128==0:
            print(time.ctime(),m,i+1)
            save(groups,path+f'/d{i//128:02d}.inputs')
            groups=[]

if __name__=='__main__':prepare(sys.argv[1])
