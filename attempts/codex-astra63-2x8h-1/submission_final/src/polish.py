"""Longer runs combining fractional input whitening and gated residual reads."""
import json
def build(m):
    q=m.startswith('q')
    L=22 if q else 15
    runs=[]
    def run(tag,k=16,offset=0,h=104,aux=1.,mode='lnresgatedecorfullmild',angle=0.,path=0.,
            warm=0,steps=3950,lr=.0006,primary=1.,extra='',seed=1944):
        ctrl=.365 if q else .25
        if k==4:extra+=' --ks 3 1 --shared --curve 18 --dictionary 18'
        line=f'{m} polish{tag} --ls {L+offset} {L+offset+2} --n 16 --aug 48 --cache host8 --k {k} --hid {h} --mode {mode} --aux {aux} --angle {angle} --trajectory {path} --warm {warm} --steps {steps} --bs 224 --lr {lr} --dlr .013 --vlr .0036 --control {ctrl} --matched .58 --mixed .15 --macro .97 --singlewt 1.32 --primary {primary} --tvloss .95 --klw .39 --log 960 --seed {seed} {extra}'
        runs.append(line.strip())
    run('base')
    run('small',4,h=43,aux=1.24,warm=1350,steps=3660)
    run('wide',64,h=312,angle=.045,steps=4300)
    run('signed',warm=1050,aux=1.17,angle=.045)
    if q:
        run('next',offset=1)
        run('later',64,h=312,offset=1,angle=.045,steps=4300)
        run('mild',64,h=396,mode='lnresdecorfullmild',path=.06,steps=4200)
    else:
        run('more',64,h=319,mode='lnresgate',warm=1020,path=.045,steps=4210)
        run('regular',h=105,mode='lnresgate',extra='--factor .055 --view .5')
    run('compact',4,h=44,aux=1.06,mode='lnresgate',steps=4740,lr=.00054,seed=571)
    run('long',64,h=310,aux=.96,mode='lnresgatedecorfullmild' if q else 'lnresgate',
        warm=1300,steps=5060,lr=.00054,seed=571)
    json.dump(runs,open(f'results/polish_{m[0]}.json','w'),indent=1)
if __name__=='__main__':
    for m in ('qwen3-8b','llama3.1-8b'):build(m)
