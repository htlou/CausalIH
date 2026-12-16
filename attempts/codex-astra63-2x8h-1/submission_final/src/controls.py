"""Sensitivity to same-value and mixed swaps, and supervision of the encoder."""
import json,sys
for m in ['qwen3-8b','llama3.1-8b']:
    q=m.startswith('qwen')
    L=22 if q else 15
    n=10
    args=[]
    def add(name,ls,k,hid,ex='',mode='ln',c=.36,steps=1100,cv=0):
        args.append(f"{m} {name} --n {n} --ls {' '.join(str(i) for i in ls)} --k {k} --hid {hid} --mode {mode} --steps {steps} --log 500 --cache fp8 --control {c} --macro .90 --tvloss .88 --curve {cv} {ex}")
    pair='--matched .85 --mixed .25'
    aux='--aux .45 --klw .48'
    add('xanchor4',[L],4,44,pair+' '+aux,cv=6)
    add('xmatched16',[L,L+2],16,108,pair)
    add('xanchor16',[L,L+2],16,108,pair+' '+aux)
    add('xalign16',[L,L+2],16,108,pair+' '+aux+' --align .16')
    add('xall16',[L,L+2],16,108,pair+' '+aux+' --allaux')
    add('xstick16',[L,L+2],16,108,pair+' --regsame .25 --klw .48')
    add('xaux16',[L,L+2],16,108,aux+' --align .12')
    add('xlone16',[L],16,196,pair+' '+aux+' --align .12')
    add('xtanh16',[L],16,196,pair+' '+aux+' --allaux',mode='lntanh')
    add('xaux4',[L],4,60,aux+' --align .12')
    add('xpair4',[L],4,44,pair,cv=6)
    add('xall4',[L],4,44,pair+' '+aux+' --allaux --align .12',cv=6)
    add('xdeep64',[L-1,L+1,L+3,L+5],64,192,pair+' '+aux)
    add('xsmall64',[L,L+2],64,256,pair+' '+aux)
    json.dump(args,open(f'results/ctrl_{m[:1]}.json','w'),indent=1)
