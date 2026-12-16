"""Low-dimensional experiments, including grouped nonlinear decoder blocks."""
import json
for m in ['qwen3-8b','llama3.1-8b']:
    q=m.startswith('qwen');L=22 if q else 15
    n=6 if q else 8
    args=[]
    def add(name,ls,ks,extra='',hid=22,cv=6,mode='ln',c=.34,aux=.45,matched=.66,lr=.0007,steps=1000,seed=17):
        args.append(f"{m} {name} --n {n} --ls {' '.join(str(i) for i in ls)} --k 4 --ks {' '.join(str(i) for i in ks)} --mode {mode} --hid {hid} --curve {cv} --steps {steps} --log 500 --cache fp8 --control {c} --macro .90 --tvloss .86 --matched {matched} --mixed .20 --klw .45 --aux {aux} --seed {seed} --lr {lr} {extra}")
    add('karc2',[L,L+2],[3,1])
    add('karc1',[L-1,L+1],[3,1])
    add('karc3',[L+1,L+3],[3,1])
    add('kha',[L,L+2],[1,3])
    add('kr1',[L],[4],hid=44)
    add('kr3',[L+1],[4],hid=44)
    add('kr4',[L],[4],hid=36,cv=8)
    add('kr5',[L],[4],hid=36,cv=8,c=.26)
    add('kstrong',[L],[4],hid=36,cv=8,aux=1.25,lr=.001)
    add('kcompact',[L],[4],hid=32,cv=9,aux=.9,lr=.001,c=.30,extra='--allaux')
    add('kcurveearly',[L,L+2],[3,1],hid=17,cv=8,lr=.001,c=.28)
    add('ksimple',[L],[4],hid=64,cv=0,c=.27)
    json.dump(args,open(f'results/compact_{m[:1]}.json','w'),indent=1)
