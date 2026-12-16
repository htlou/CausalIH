import os,json,torch
from safetensors.torch import save_file,load_file
from causalih.validate import load_and_validate
from cache import prefix,model_key,info,MODELS

groups=['H','P_A','P_B']
def bound(m,l):
    return float(json.load(open('/task/bounds/'+model_key(m)+'.json'))['bounds'][str(l)]['decision'])
def new(m,k):
    return dict(schema_version='causalih-codec/1',model=model_key(m),budget=k,sites=[],codecs={},groups={v:[] for v in groups})
def add_site(man,layer,owners,enc,dec,pos='decision'):
    name=f's{len(man["sites"])}'
    spec=dict(input_dim=4096,latent_dim=len(owners),encoder=enc)
    spec['decoder_blocks' if 'dims' in dec[0] else 'decoder']=dec
    man['codecs'][name]=spec
    man['sites'].append(dict(name=name,layer=layer,position=pos,codec=name))
    for g,v in enumerate(groups):
        dims=[i for i,o in enumerate(owners) if g==o]
        if dims:man['groups'][v].append(dict(site=name,dims=dims))
def write(man,tensors,root):
    m,k=man['model'],man['budget']
    path=f'{root}/artifacts/{m}/k{k}'
    os.makedirs(path,exist_ok=True)
    save_file({s:v.detach().cpu().float().contiguous().clone() for s,v in tensors.items()},path+'/features.safetensors.tmp')
    with open(path+'/manifest.json.tmp','w') as f: json.dump(man,f,indent=1)
    for n in ('manifest.json','features.safetensors'):os.replace(path+'/'+n+'.tmp',path+'/'+n)
    load_and_validate(path,info(m),m,k)
    return path
def initial(m,worlds,root):
    l=24 if m==MODELS[0] else 18
    if worlds:
        x=torch.cat([load_file(prefix(m,f'disc{i:04d}.st'))['h'][:,l].float() for i in range(0,worlds,32)])
        y=1.-2*(torch.arange(len(x))[:,None]//torch.tensor([4,2,1])%2)
        r=torch.arange(len(x))//8%4
        mu=x.mean(0)
        x=x-mu
        c=x.T@x/len(x)
        W=torch.linalg.solve(c+torch.eye(x.shape[1])*(c.trace()/150),x.T@y/len(x))
        V=torch.stack([(x[r==g]*y[r==g,g:g+1]).mean(0) for g in range(3)],dim=1)
        V=V/V.norm(dim=0)*bound(m,l)*.55
    else:
        W=torch.zeros(4096,3)
        V=W.clone()
    for k in [4,16,64,256]:
        man=new(m,k)
        add_site(man,l,[0,1,2],[dict(op='linear',weight='W')],[dict(op='linear',weight='V')])
        write(man,dict(W=W.T,V=V),root)
if __name__=='__main__':
    import sys
    for m in MODELS:initial(m,int(sys.argv[1]),sys.argv[2])
