"""Investigate regularization, number of passes and donor consistency."""
import json
def grid(m,run='reg',aug=12):
    q=m.startswith('qwen')
    L=22 if q else 15
    n=16
    out=[]
    def add(tag,layers=(0,2),k=16,hid=108,mode='lnres',aux=1.05,c=None,cv=0,rank=0,contrast=0,matched=.55,kl=.38,tv=.95,extra='',steps=2450,seed=702,bs=192,lr=.00062,drop=0,dlr=.014):
        if c is None:c=.37 if q else .27
        ls=' '.join(str(L+i) for i in layers)
        cmd=f'{m} {run}{tag} --n {n} --aug {aug} --cache host8 --ls {ls} --k {k} --hid {hid} --curve {cv} --dictionary {rank} --mode {mode} --aux {aux} --klw {kl} --tvloss {tv} --control {c} --macro .95 --matched {matched} --mixed .20 --contrast {contrast} --drop {drop} --steps {steps} --log 800 --bs {bs} --seed {seed} --lr {lr} --vlr .0038 --dlr {dlr} {extra}'
        out.append(cmd.strip())
    if run=='reg':
        add('res')
        add('res4',(0,),4,hid=35,cv=8)
        add('large',k=64,hid=338,aux=.85,steps=2700)
        add('whiten',mode='lnresdecor')
        add('diag',mode='lnresdiag')
        add('cos',mode='lnrescosine')
        add('cos4',(0,),4,hid=35,mode='lnrescosine',cv=8)
        add('smooth4',(0,),4,hid=35,mode='lnres',cv=8,drop=.07)
        add('sigmoid',mode='lnrestanh')
        add('same',extra='--regsame .12')
        add('ultra',aux=2.,c=.50,extra='--regsame .08')
        add('sparse',aux=1.85,extra='--align .025',drop=.065)
        add('twin',(-1,0,2),16,hid=71,aux=.75)
        add('big',(-1,0,2,3),64,hid=196,aux=.75)
        add('full',(-1,0,2,3),128,hid=296,aux=1.)
        add('long',k=64,hid=320,steps=4700)
        add('long4',(0,),4,hid=35,cv=8,steps=4800)
    json.dump(out,open(f'results/{run}_{m[0]}.json','w'),indent=1)
if __name__=='__main__':
    for m in ['qwen3-8b','llama3.1-8b']:grid(m)
