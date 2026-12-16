"""Average several learned additive maps at shared sites. Concatenate latent
coordinates without sharing them between variables. Use one residual branch per
member for independent hidden layer normalization and nonlinearities."""
import os,json,sys,copy,torch,hashlib
from safetensors.torch import load_file,save_file
from causalih.validate import load_and_validate
from causalih.models import load_lock,model_info
from causalih.codec import build_codecs,param_limit

def read_model(folder):
    man=json.load(open(folder+'/manifest.json'))
    t=load_file(folder+'/features.safetensors')
    return man,t

class Tensors:
    def __init__(self):
        self.t={};self.shared={}
    def add(self,name,x):
        z=x.float().contiguous()
        key=(tuple(z.shape),hashlib.sha256(z.numpy().tobytes()).digest())
        if key in self.shared:return self.shared[key]
        assert name not in self.t,name
        self.t[name]=z.clone()
        self.shared[key]=name
        return name
    def transfer(self,ops,t,prefix,scale=1.):
        def convert(op,islast=False):
            z=dict(op)
            for x in ['weight','bias']:
                if op.get(x) is not None:
                    name=op[x]
                    z[x]=self.add(prefix+'.'+name,t[name]*(scale if islast else 1.0))
            if 'body' in op:z['body']=self.transfer(op['body'],t,prefix)
            if 'gate' in op:
                z['gate']=convert(op['gate'])
                z['up']=convert(op['up'])
            return z
        return [convert(op,i==len(ops)-1) for i,op in enumerate(ops)]

def members_at(ls,weights,s):
    items=[]
    for (man,t),weight in zip(ls,weights):
        sites=[q for q in man['sites'] if q['layer']==s]
        if not sites:continue
        site,=sites
        spec=man['codecs'][site['codec']]
        groups={g:next((e['dims'] for e in es if e['site']==site['name']),[]) for g,es in man['groups'].items()}
        items.append((spec,t,groups,weight))
    return items

def merge_layer(store,prefix,items):
    def add(name,x):return store.add(prefix+'.'+name,x)
    k=sum(e[0]['latent_dim'] for e in items)
    if len(items)==1:
        spec,t,g,weight=items[0]
        ret=dict(input_dim=4096,latent_dim=k,encoder=store.transfer(spec['encoder'],t,prefix+'.e'))
        if 'decoder' in spec:ret['decoder']=store.transfer(spec['decoder'],t,prefix+'.d',weight)
        else:ret['decoder_blocks']=[dict(dims=q['dims'],ops=store.transfer(q['ops'],t,prefix+'.d',weight)) for q in spec['decoder_blocks']]
        return ret,g
    groups={};starts=[];offset=0
    first=[];bs=[];branches=[];center=None
    for i,(spec,t,g,_) in enumerate(items):
        starts.append(offset)
        for name,ids in g.items():groups.setdefault(name,[]).extend([v+offset for v in ids])
        offset+=spec['latent_dim']
        enc=spec['encoder']
        assert enc[0]['op']=='add' and enc[1]['op']=='linear'
        if center is None:center=t[enc[0]['bias']].float()
        w=t[enc[1]['weight']].float()
        first.append(w)
        b=w@(t[enc[0]['bias']].float()-center)
        if 'bias' in enc[1]:b+=t[enc[1]['bias']]
        bs.append(b)
        branches.append(enc[2:])
    # Place the projected hidden features of all members into one activation.
    # A residual branch writes its result to a reserved set of initially zero entries.
    # A gated residual branch needs two outer operations to stay inside
    # the permitted nesting depth. Carry its intermediate hidden vector
    # through a separate set of initially zero channels in the encoder.
    h=sum(len(w) for w in first)
    def gated(enc):
        return (len(enc)>=2 and enc[-2]['op']=='residual'
                and any(x['op']=='glu' for x in enc[-2]['body']))
    extra=sum(len(w) for w,e in zip(first,branches) if gated(e))
    n=h+k+extra
    carry=h+k
    sel=torch.eye(n)[h:h+k].clone()
    ops=[dict(op='add',bias=add('center',center)),
         dict(op='linear',weight=add('W',torch.cat(first+[torch.zeros(n-h,4096)])),
              bias=add('b',torch.cat(bs+[torch.zeros(n-h)])))]
    off=0
    for i,((spec,t,g,weight),enc) in enumerate(zip(items,branches)):
        pr=prefix+'.e'+str(i);tk=spec['latent_dim'];a=starts[i]
        if len(enc)==0:
            # Plain linear encoder. Assign these coordinates in the last projection.
            off+=len(first[i])
            continue
        take=torch.eye(n)[off:off+len(first[i])]
        body=[dict(op='linear',weight=store.add(pr+'.take',take))]
        off+=len(first[i])
        j=max(j for j,op in enumerate(enc) if op['op']=='linear')
        if gated(enc):
            w=t[enc[-1]['weight']]
            width=len(first[i])
            assert j==len(enc)-1 and w.shape==(tk,width)
            # First residual writes the pre-gate hidden vector into carry.
            # Its successor adds the gated correction to those same rows.
            transfer=store.add(pr+'.move',torch.eye(n)[carry:carry+width])
            back=store.add(pr+'.back',torch.eye(n)[:,carry:carry+width])
            body+=store.transfer(enc[:-2],t,pr)
            body.append(dict(op='linear',weight=back))
            ops.append(dict(op='residual',body=body))
            body=[dict(op='linear',weight=transfer)]
            body+=store.transfer(enc[-2]['body'],t,pr)
            body.append(dict(op='linear',weight=back))
            ops.append(dict(op='residual',body=body))
            sel[a:a+tk].zero_()
            sel[a:a+tk,carry:carry+width]=w
            carry+=width
            continue
        body+=store.transfer(enc[:j],t,pr)
        w=t[enc[j]['weight']]
        assert w.size(0)==tk and not enc[j].get('bias')
        z=torch.zeros(n,w.size(1));z[h+a:h+a+tk]=w
        body.append(dict(op='linear',weight=store.add(pr+'.write',z)))
        body+=store.transfer(enc[j+1:],t,pr)
        ops.append(dict(op='residual',body=body))
    assert carry==n
    off=0
    for i,enc in enumerate(branches):
        if not enc:
            for j in range(len(first[i])):
                sel[starts[i]+j]=0;sel[starts[i]+j,off+j]=1
        off+=len(first[i])
    ops.append(dict(op='linear',weight=add('out',sel)))
    ret=dict(input_dim=4096,latent_dim=k,encoder=ops)
    if all('decoder' in spec for spec,*_ in items):
        d=torch.cat([t[spec['decoder'][0]['weight']]*w for spec,t,g,w in items],1)
        ret['decoder']=[dict(op='linear',weight=add('D',d))]
    else:
        blocks=[]
        for i,(spec,t,g,w) in enumerate(items):
            pr=prefix+'.d'+str(i)
            if 'decoder' in spec:
                mat=t[spec['decoder'][0]['weight']]
                for var,dims in g.items():
                    if not dims:continue
                    col=store.add(pr+'.'+var,mat[:,dims]*w)
                    blocks.append(dict(dims=[j+starts[i] for j in dims],ops=[dict(op='linear',weight=col)]))
            else:
                for q in spec['decoder_blocks']:
                    blocks.append(dict(dims=[j+starts[i] for j in q['dims']],ops=store.transfer(q['ops'],t,pr,w)))
        ret['decoder_blocks']=blocks
    return ret,groups

def combine(out,m,budget,folders,weights=None,verify=True):
    ls=[read_model(p) for p in folders]
    if weights is None:weights=[1./len(ls)]*len(ls)
    layers=sorted({s['layer'] for man,t in ls for s in man['sites']})
    store=Tensors();groups={};specs={};sites=[]
    for L in layers:
        items=members_at(ls,weights,L)
        site=f's{L}';pr=f'c{L}'
        spec,g=merge_layer(store,pr,items)
        sites.append(dict(layer=L,name=site,codec=pr,position='decision'))
        specs[pr]=spec
        for var,ids in g.items():
            if ids:groups.setdefault(var,[]).append(dict(site=site,dims=ids))
    size=sum(t.numel() for t in store.t.values())
    if size>param_limit(4096,budget):raise ValueError(f'{size} params for k={budget}')
    man=dict(schema_version='causalih-codec/1',model=m,budget=budget,sites=sites,codecs=specs,groups=groups,
             notes='Average learned residual changes before norm limiting. '+json.dumps(list(zip(folders,weights))))
    os.makedirs(out,exist_ok=True)
    json.dump(man,open(out+'/manifest.json','w'),indent=1)
    save_file(store.t,out+'/features.safetensors')
    load_and_validate(out,model_info(load_lock(),m),m,budget)
    if verify:
        models=[build_codecs(a,t) for a,t in ls];compiled=build_codecs(man,store.t)
        for site in sites:
            l=site['layer'];c=compiled[site['codec']]
            x=torch.randn(50,4096)
            a=c.decode(c.encode(x));b=0
            for r,(am,_) in enumerate(ls):
                for ss in am['sites']:
                    if ss['layer']==l:
                        z=models[r][ss['codec']];b=b+weights[r]*z.decode(z.encode(x))
            rel=(a-b).norm()/b.norm().clamp_min(1.e-8)
            assert float(rel)<.002,rel
    return size

def merge(m,name,k,parts):
    dirs=[];weights=[]
    for tag in parts:
        f=tag.split(',')
        dirs.append(f'results/{f[0]}/{m}/k{f[1]}')
        weights.append(float(f[2]) if len(f)>2 else 1./len(parts))
    return combine(f'results/{name}/{m}/k{k}',m,int(k),dirs,weights)
if __name__=='__main__':
    torch.set_num_threads(6)
    print(merge(sys.argv[1],sys.argv[2],sys.argv[3],sys.argv[4:]))
