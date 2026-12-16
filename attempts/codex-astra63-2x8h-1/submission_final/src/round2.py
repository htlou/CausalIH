import json
for m in ['llama3.1-8b','qwen3-8b']:
    q=m.startswith('qwen')
    n=8;L=22 if q else 15
    args=[]
    def add(name,ls,k,hid=0,mode=None,c=.35,extras='',steps=850):
        mode=mode or ('ln' if hid else 'linear')
        args.append(f"{m} {name} --n {n} --ls {' '.join(str(i) for i in ls)} --k {k} --mode {mode} --hid {hid} --steps {steps} --log 300 --cache fp8 --control {c} --macro .92 --tvloss .87 {extras}")
    add('arc4',[L],4,44,extras='--curve 6')
    add('arc4b',[L+1],4,44,extras='--curve 6')
    add('arc4c',[L-1],4,44,extras='--curve 6')
    add('arc4deep',[L,L+2],4,22,extras='--ks 3 1 --curve 6')
    if not q:
        add('one4',[L],4)
        add('non4',[L],4,60)
        add('one16',[L],16)
        add('non16',[L],16,192)
        add('early16',[L-1],16,192)
        add('early13',[L-2],16,192)
        add('two16',[L,L+2],16)
        add('two16n',[L,L+2],16,108)
        add('three16n',[L-1,L+1,L+3],16,74)
        add('four16n',[L-1,L+1,L+3,L+5],16,56)
        add('two64n',[L,L+2],64,256)
        add('four64n',[L-1,L+1,L+3,L+5],64,192)
    json.dump(args,open(f'results/round2_{m[:1]}.json','w'),indent=1)
