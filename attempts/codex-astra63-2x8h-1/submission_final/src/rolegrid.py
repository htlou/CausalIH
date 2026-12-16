"""Recipient / donor asymmetry in the signed anchor objective. These runs
leave all interchange targets intact, varying only the auxiliary weighting,
capacity, and the extent of projection sharing."""
import json
def grid(m):
    q=m.startswith('q')
    L=22 if q else 15
    runs=[]
    def add(tag,recipient=1.,perm=1.,aux=1.1,h=46,k=4,mode='lnres',share=True,steps=2680,
            angles=0.,distance=2,ctrl=None,rank=18,cv=16):
        flags='--shared' if share else ''
        if k==4:flags+=f' --ks 3 1 --curve {cv} --dictionary {rank}'
        ctl=ctrl or (.36 if q else .245)
        cmd=f'{m} role{tag} --n 16 --aug 48 --cache host8 --ls {L} {L+distance} --k {k} --hid {h} --mode {mode} --aux {aux} --steps {steps} --bs 224 --lr .00063 --dlr .015 --vlr .0038 --macro .98 --matched .56 --mixed .13 --klw .38 --tvloss .96 --control {ctl} --singlewt 1.46 --log 920 --seed 776 --recipient {recipient} --perm {perm} --angle {angles} {flags}'
        runs.append(cmd.strip())
    add('all')
    add('donor',0.)
    add('less',.15,.4)
    add('h',.15,0.)
    add('both',1.,.18)
    add('gate',.05,.48,mode='lnresgate',h=43,rank=18)
    add('angle',.12,.27,mode='lnresdecorfullmild',angles=.08)
    add('late',.18,.35,distance=1)
    add('wide',.15,.35,h=52,rank=12,cv=28)
    add('wide16',.15,.6,h=200,k=16,angles=.08)
    add('all16',1.,1.,h=200,k=16,angles=.08)
    add('standard',.1,.44,h=108,k=16,share=False)
    add('deep',.18,.61,h=317,k=64,share=False,angles=.07,steps=3500)
    json.dump(runs,open(f'results/role_{m[0]}.json','w'),indent=1)
if __name__=='__main__':
    for m in ['qwen3-8b','llama3.1-8b']:grid(m)
