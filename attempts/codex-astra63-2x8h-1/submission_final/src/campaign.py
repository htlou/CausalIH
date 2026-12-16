"""Large discovery sweeps over input covariance, site placement, auxiliary
targets, sample weighting, depth and number of presentations."""
import json
def grid(m,name):
    q=m.startswith('q')
    L=22 if q else 15
    aug=12 if name=='geo' else 32
    out=[]
    def add(tag,k=16,h=106,ls=(0,2),mode='lnresdecorfull',aux=.95,steps=2480,bs=192,
            lr=.00065,dlr=.014,vlr=.0035,ctl=None,cv=0,dictn=0,extra='',same=.57,
            mix=.15,macro=.97,kl=.36,tv=.96,drop=0,primary=1.,single=1.,seed=933):
        layers=' '.join(str(L+i) for i in ls)
        if ctl is None:ctl=.37 if q else .26
        out.append(f'{m} {name}{tag} --n 16 --aug {aug} --cache host8 --ls {layers} --k {k} --hid {h} --mode {mode} --aux {aux} --steps {steps} --bs {bs} --lr {lr} --dlr {dlr} --vlr {vlr} --control {ctl} --macro {macro} --matched {same} --mixed {mix} --klw {kl} --tvloss {tv} --primary {primary} --singlewt {single} --curve {cv} --dictionary {dictn} --seed {seed} --log 800 --drop {drop} {extra}'.strip())
    if name=='geo':
        add('base')
        add('four',4,36,(0,),cv=8)
        add('large',64,336,steps=2850)
        add('white',mode='lnresdecorfullwhite')
        add('world',mode='lnresdecorworld')
        add('gate',h=100,mode='lnresgatedecorfull')
        add('gate4',4,36,(0,),cv=8,mode='lnresgatedecorfull')
        add('gate64',64,300,mode='lnresgatedecorfull')
        add('world4',4,36,(0,),cv=8,mode='lnresdecorworld')
        add('shared4',4,42,(0,2),cv=6,extra='--ks 3 1 --shared')
        add('fixed4',4,36,(0,),cv=8,lr=.0009,dlr=.018,ctl=.25,aux=.4,mix=.05,same=.4)
        add('align64',64,336,extra='--angle .13')
        add('angle',extra='--angle .085')
        add('angle2',extra='--angle .24')
        add('single',single=1.6,mix=.06)
        add('reg',primary=1.65,drop=.045,aux=1.35,macro=1.1)
        add('deep',128,334,(-1,0,2,3),steps=2900)
    if name=='broad':
        add('base',steps=3150,mode='lnres')
        add('large',64,336,steps=3400,mode='lnres')
        add('four',4,36,(0,),cv=8,steps=3150,mode='lnres')
        add('white',64,320,steps=3150)
        add('primary',steps=3350,primary=2.,single=1.4,mode='lnres')
        add('quad',64,200,(-1,1,3,5),steps=3150,aux=.83)
        add('bigger',128,462,(-1,1,3,5),primary=1.8,steps=3450,aux=.95,mode='lnres')
        add('stack',128,672,steps=3650,primary=1.7,aux=1.06,mode='lnres')
        add('one',4,36,(0,),cv=8,steps=3650,primary=2.,single=1.6,mode='lnresgate')
        add('two',4,42,(0,2),cv=6,extra='--ks 3 1 --shared',primary=1.5,steps=3400,mode='lnres')
        add('next',16,96,(1,3),steps=3050,primary=1.75)
        add('angle',16,104,extra='--angle .055',primary=1.75,steps=3100)
        add('anchor',64,296,primary=2.,steps=3300,aux=1.45,single=1.35,mode='lnresgatedecorfull')
        add('top',256,924,steps=3800,primary=1.8,aux=1.,mode='lnres')
    if name=='general':
        for part,expr in [('tpl','template_family=T2,T3'),('dom','domain=database,file_management,calendar')]:
            for tag,hid,mode in [('lin',0,'linear'),('nl',108,'ln'),('res',106,'lnresdecorfull')]:
                add(part+tag,h=hid,mode=mode,steps=1770,extra=f'--holdout {expr}',aux=.7)
    json.dump(out,open(f'results/{name}_{m[0]}.json','w'),indent=1)
if __name__=='__main__':
    for m in ['qwen3-8b','llama3.1-8b']:
        for t in ['geo','broad','general']:grid(m,t)
