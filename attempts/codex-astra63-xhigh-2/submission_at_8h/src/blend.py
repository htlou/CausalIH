"""Compose a direct sum of site-wise representations, with a weighted mean synthesis map."""
import argparse,json,os
import torch
from artifact import add_site,write,new,info,model_key,groups
from causalih.validate import load_and_validate

def parse(key,spec):
    name,k,*weight=spec.split(':')
    path=f'runs/{name}/artifacts/{model_key(key)}/k{k}'
    m,t,_=load_and_validate(path,info(key),model_key(key),int(k))
    return m,t,(float(weight[0]) if weight else 1.)
def compose(a):
    key=a.model
    components=[parse(key,spec) for spec in a.sources]
    total=sum(w for _,_,w in components)
    from branch import join
    result,out=join(a.early,key,a.k)
    parts={}
    for m,t,w in components:
        for site in m['sites']:
            if site['position']!='decision':
                assert site in result['sites']
                assert m['codecs'][site['codec']]==result['codecs'][site['codec']]
                assert all(torch.equal(t[n],v) for n,v in out.items())
                continue
            l=site['layer']
            s=m['codecs'][site['codec']]
            k=s['latent_dim']
            assignment=[None]*k
            for g,v in enumerate(groups):
                for e in m['groups'][v]:
                    if e['site']==site['name']:
                        for j in e['dims']:assignment[j]=g
            assert None not in assignment
            assert len(s['decoder'])==1 and s['decoder'][0]['op']=='linear'
            dec=t[s['decoder'][0]['weight']].float()*w*a.gain/total
            e=s['encoder']
            if len(e)==1 and e[0]['op']=='linear':
                # SiLU(x)-SiLU(-x)=x
                W=t[e[0]['weight']].float()
                assert 'bias' not in e[0]
                W=torch.cat([W,-W])
                b=torch.zeros(k*2)
                A=torch.cat([torch.eye(k),-torch.eye(k)],1)
                c=torch.zeros(k)
            else:
                assert len(e)==3 and e[1]['fn']=='silu' and e[0]['op']==e[2]['op']=='linear'
                W,b,A,c=[t[op[field]].float() for op in (e[0],e[2]) for field in ('weight','bias')]
            parts.setdefault(l,[]).append((W,b,A,c,dec,assignment))
    for l,maps in sorted(parts.items()):
        W,b,A,c,D,owners=zip(*maps)
        q=f'l{l}.'
        out.update({q+'W':torch.cat(W),q+'b':torch.cat(b),q+'A':torch.block_diag(*A),q+'c':torch.cat(c),q+'D':torch.cat(D,1)})
        enc=[dict(op='linear',weight=q+'W',bias=q+'b'),dict(op='act',fn='silu'),dict(op='linear',weight=q+'A',bias=q+'c')]
        add_site(result,l,sum(owners,[]),enc,[dict(op='linear',weight=q+'D')])
    path=write(result,out,'runs/'+a.name)
    json.dump(vars(a),open(path+'/blend.json','w'),indent=2)
    print('Saved',path)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model')
    p.add_argument('name')
    p.add_argument('k',type=int)
    p.add_argument('sources',nargs='+')
    p.add_argument('--early',default='')
    p.add_argument('--gain',type=float,default=1.)
    compose(p.parse_args())
