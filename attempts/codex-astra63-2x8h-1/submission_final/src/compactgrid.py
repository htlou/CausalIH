"""Fine-tuning after paired signed-variable pretraining. Small models use
one output coordinate per variable plus a repeated authority coordinate."""
import json

def build(m):
    q=m.startswith('q')
    l=22 if q else 15
    rows=[]
    def add(tag,k=4,mode='lnresgate',hid=43,cv=16,rank=18,aux=1.15,warm=1450,tie=.2,
            trajectory=0.,angle=0.,before=0,after=2,seed=942,steps=3460,extra=''):
        ctrl=.36 if q else .25
        f='--shared --ks 3 1 --curve %d --dictionary %d'%(cv,rank) if k==4 else ''
        row=(f'{m} compacted{tag} --ls {l+before} {l+after} --n 16 --aug 48 --cache host8 --k {k} --hid {hid} '
             f'--mode {mode} --bs 224 --aux {aux} --warm {warm} --tie {tie} --steps {steps} '
             f'--lr .00060 --dlr .014 --vlr .0036 --matched .60 --mixed .125 --control {ctrl} '
             f'--macro .96 --singlewt 1.3 --tvloss .95 --klw .4 --trajectory {trajectory} --angle {angle} '
             f'--seed {seed} --log 880 {f} {extra}')
        rows.append(row.strip())
    add('gate')
    add('tied',mode='lnres',hid=46,aux=1.45,tie=.42,warm=1890,cv=18,angle=.045)
    add('path',trajectory=.085,seed=7611)
    add('late',mode='lnres',hid=45,rank=20,before=1 if q else 0,after=3 if q else 1)
    add('narrow',k=16,hid=98,aux=1.15,trajectory=.04)
    add('next',k=16,mode='lnresdecorfullmild',hid=106,aux=.95,before=1 if q else 0,after=3 if q else 2,angle=.035)
    add('long',mode='lnres',hid=48,rank=16,cv=24,aux=1.15,tie=.16,warm=2320,steps=4780)
    add('later',mode='lnresgate',hid=43,rank=18,cv=20,aux=.73,tie=.24,warm=1670,steps=4040,extra='--factor .035 --view .5')
    json.dump(rows,open(f'results/compacted_{m[0]}.json','w'),indent=1)
if __name__=='__main__':
    for m in ['qwen3-8b','llama3.1-8b']:build(m)
