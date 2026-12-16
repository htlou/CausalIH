"""Factorial replication with repeated response codes and signed initialization.
Run once all 48 or 64 discovery chunks are ready. Pass the resulting JSON to
sweep.py. Suffix lengths are shared across each grid.
"""
import json

def grid(m,name):
    q=m.startswith('q')
    L=22 if q else 15
    aug={'latent':32,'last':48,'small':48}[name]
    rows=[]
    def add(tag,k=16,hid=103,layers=(0,2),mode='lnres',aux=1.0,post=0.,warm=0,steps=2430,
            bs=256,lr=.00065,dlr=.014,vlr=.0037,ctrl=None,cv=0,rank=0,extra='',same=.58,
            mixed=.14,macro=.965,kl=.38,tv=.94,drop=0,primary=1.,single=1.25,seed=7611):
        ls=' '.join(str(L+x) for x in layers)
        if ctrl is None:ctrl=.36 if q else .25
        cmd=(f'{m} {name}{tag} --n 16 --aug {aug} --cache host8 --ls {ls} --k {k} --hid {hid} --mode {mode} '
             f'--aux {aux} --post {post} --warm {warm} --steps {steps} --bs {bs} --lr {lr} --dlr {dlr} --vlr {vlr} '
             f'--control {ctrl} --macro {macro} --matched {same} --mixed {mixed} --klw {kl} --tvloss {tv} '
             f'--primary {primary} --singlewt {single} --curve {cv} --dictionary {rank} --seed {seed} --log 850 --drop {drop} {extra}')
        rows.append(cmd.strip())
    if name=='latent':
        add('base')
        add('next',post=.42)
        add('pre',warm=1050)
        add('both',post=.42,warm=1050)
        add('lin',hid=0,mode='linear')
        add('lin64',k=64,hid=0,mode='linear')
        add('big',k=64,hid=330,post=.38,warm=950)
        add('four',4,46,cv=12,rank=18,extra='--shared --ks 3 1')
        add('fourpre',4,46,cv=12,rank=18,extra='--shared --ks 3 1',warm=1450,post=.32)
        add('gate',hid=99,mode='lnresgate',warm=920,post=.21)
    if name=='last':
        add('mlp',steps=3050)
        add('res64',k=64,hid=346,steps=3400)
        add('res96',k=96,hid=512,steps=3700)
        add('gated',k=64,hid=300,mode='lnresgate',steps=3400)
        add('g16',hid=98,mode='lnresgate',steps=3300)
        add('tiny',4,46,cv=12,rank=18,extra='--shared --ks 3 1',steps=3350)
        add('wide',k=128,hid=564,mode='lnresgate',steps=3760)
        add('deep64',64,192,(-1,1,3,5),steps=3400)
        add('deep',128,325,(-1,1,3,5),steps=3690)
        add('decor',k=64,hid=300,mode='lnresgatedecorfullmild',steps=3450)
        add('coord',k=16,hid=105,steps=3400,post=.2,aux=1.6,single=1.5)
        add('select',k=64,hid=318,aux=1.4,post=.12,steps=3750,extra='--angle .09')
        add('warm',k=96,hid=477,mode='lnres',steps=3690,warm=1280)
    if name=='small':
        def four(tag,h=44,rank=20,ls=(0,2),ks='3 1',groups='012 0',mode='lnres',aux=1.,cv=15,**kw):
            add(tag,4,h,ls,mode=mode,aux=aux,cv=cv,rank=rank,extra=f'--shared --each --ks {ks} --groups {groups}',steps=2950,**kw)
        four('core')
        four('aux',aux=1.65)
        four('gate',43,18,mode='lnresgate')
        four('wide',50,14,cv=24)
        four('late',ls=(1,3))
        four('mixed',ks='1 3',groups='0 012')
        four('middle',ls=(0,1))
        four('firm',mode='lnresdecorfullmild')
        four('start',warm=1200)
        four('shift',post=.44)
        four('closer',aux=1.25,primary=2.,single=1.6,same=.4,mixed=.05)
        four('tri',h=42,rank=18,ls=(-1,0,2),ks='1 2 1',groups='0 12 0')
        four('split',ls=(-1,1),ks='2 2',groups='12 00',aux=.55)
        four('scalar',42,0,cv=6,post=.28)
    json.dump(rows,open(f'results/{name}_{m[0]}.json','w'),indent=1)
if __name__=='__main__':
    for m in ['qwen3-8b','llama3.1-8b']:
        for name in ('latent','last','small'):grid(m,name)
