"""Encoder, decoder geometry and auxiliary supervision comparisons."""
import json
def grid(m,run,aug=0):
    q=m.startswith('qwen')
    L=22 if q else 15
    n=16
    out=[]
    def add(tag,layers=(0,2),k=16,hid=105,mode='lnres',aux=.8,c=None,cv=0,rank=0,contrast=0,matched=.65,kl=.4,tv=.91,extra='',steps=1700,seed=41,bs=192,lr=.0007,drop=0):
        if c is None:c=.345 if q else .245
        ls=' '.join(str(L+i) for i in layers)
        cmd=f'{m} {run}{tag} --n {n} --aug {aug} --cache host8 --ls {ls} --k {k} --hid {hid} --curve {cv} --dictionary {rank} --mode {mode} --aux {aux} --klw {kl} --tvloss {tv} --control {c} --macro .94 --matched {matched} --mixed .20 --contrast {contrast} --drop {drop} --steps {steps} --log 600 --bs {bs} --seed {seed} --lr {lr} --vlr .004 --dlr .018 {extra}'
        out.append(cmd.strip())
    if run=='vary':
        add('res')
        add('dict',(0,),4,43,cv=14,rank=22,aux=1.1)
        add('curve',(0,),4,35,cv=8,aux=1.1)
        add('aux',mode='ln',aux=1.3)
        add('contrast',mode='ln',contrast=.65)
        add('rescv',contrast=.3)
        add('smooth',mode='ln',drop=.06)
        add('match',mode='ln',aux=1.4,matched=.35)
        add('dict16',hid=90,rank=26,contrast=.30)
        add('late',(1,3))
        add('early',(-1,2))
        add('triple',(-1,0,2),hid=71)
        add('near',(0,1))
        add('late2',(1,2))
        add('dicttwo',(0,2),4,20,cv=12,rank=12,aux=1.,extra='--ks 3 1')
        add('spline',(1,),4,42,cv=12,rank=23,aux=1.)
        add('spline2',(0,),4,42,cv=12,rank=23,aux=.45,extra='--allaux')
        add('curve2',(1,),4,35,cv=8,aux=.7)
        add('curvex',(0,2),4,20,cv=6,aux=1.,extra='--ks 1 3')
    if run=='scale':
        add('res64',k=64,hid=320,steps=2050)
        add('dict64',k=64,hid=296,rank=56,contrast=.5,steps=2050)
        add('latent64',k=64,hid=256,contrast=.8,mode='ln',steps=2050)
        add('res96',k=96,hid=512,steps=2150)
        add('deep64',(-1,0,2,3),64,hid=195,steps=2050,aux=.45)
        add('high64',k=64,hid=395,mode='ln',drop=.075,steps=2100)
        add('aux64',k=64,hid=360,mode='ln',aux=1.3,steps=2050)
        add('align64',k=64,hid=360,mode='ln',aux=.6,steps=2050,extra='--align .02')
        add('wide256',k=256,hid=1024,mode='ln',aux=.6,steps=2100)
    json.dump(out,open(f'results/{run}_{m[0]}.json','w'),indent=1)
if __name__=='__main__':
    for m in ['qwen3-8b','llama3.1-8b']:
        grid(m,'vary')
        grid(m,'scale')
