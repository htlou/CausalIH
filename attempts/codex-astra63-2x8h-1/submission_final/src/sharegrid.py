"""Low-budget site sharing. W is a shared linear input map. Each layer learns
its own residual MLP and decoders. For dictionaries, reuse the final directions.
"""
import json

def grid(m,aug=12,run='share'):
    q=m.startswith('qwen');L=22 if q else 15
    out=[]
    def add(tag,layers=(0,2),groups=('012','0'),hid=42,cv=6,rank=0,aux=.94,seed=903,extra='',steps=2060,bs=192,lr=.00065,mode='lnres',drop=0):
        c=.37 if q else .27
        ls=' '.join(str(L+i) for i in layers)
        ks=' '.join(str(len(g)) for g in groups)
        cmd=f"{m} {run}{tag} --n 16 --aug {aug} --cache host8 --ls {ls} --k 4 --ks {ks} --groups {' '.join(groups)} --hid {hid} --curve {cv} --dictionary {rank} --mode {mode} --aux {aux} --klw .38 --tvloss .96 --control {c} --macro .95 --matched .6 --mixed .16 --drop {drop} --steps {steps} --log 700 --bs {bs} --seed {seed} --lr {lr} --vlr .004 --dlr .016 --each --shared {extra}"
        out.append(cmd.strip())
    add('rep')
    add('front',groups=('0','012'))
    add('late',layers=(1,3))
    add('dict',hid=46,cv=12,rank=18)
    add('wide',layers=(-1,2),hid=48,cv=4)
    add('triple',layers=(-1,0,2),groups=('0','12','0'),hid=41)
    add('triple2',layers=(-1,1,3),groups=('12','0','0'),hid=41)
    add('pa',groups=('012','1'))
    add('pb',groups=('012','2'))
    add('hor',groups=('00','12'))
    add('mer',layers=(0,1),groups=('012','0'),aux=1.5)
    add('line',layers=(0,2),groups=('012','0'),cv=0,hid=60)
    add('single',layers=(0,),groups=('0121',),cv=7,hid=41)
    add('singleb',layers=(0,),groups=('0122',),cv=7,hid=41)
    add('singleh',layers=(0,),groups=('0120',),cv=7,hid=41)
    json.dump(out,open(f'results/{run}_{m[0]}.json','w'),indent=1)
if __name__=='__main__':
    for m in ['qwen3-8b','llama3.1-8b']:grid(m)
