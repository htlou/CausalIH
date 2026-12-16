import json
for m in ['qwen3-8b','llama3.1-8b']:
    q=m.startswith('qwen')
    n=7 if q else 6
    L=22 if q else 16
    args=[]
    def add(name,ls,k,hid=0,mode=None,c=.35,extras='',steps=820):
        mode=mode or ('ln' if hid else 'linear')
        args.append(f"{m} {name} --n {n} --ls {' '.join(str(i) for i in ls)} --k {k} --mode {mode} --hid {hid} --steps {steps} --log 250 --cache cuda --control {c} --macro .92 --tvloss .87 {extras}")
    add('one4',[L],4)
    add('non4',[L+1],4,60)
    add('two4',[L,L+2],4,28,extras='--ks 3 1')
    add('one16',[L],16)
    add('non16',[L],16,192)
    add('two16',[L,L+2],16)
    add('two16n',[L,L+2],16,108)
    add('three16n',[L-1,L+1,L+3],16,74)
    add('four16n',[L-1,L+1,L+3,L+5],16,56)
    add('four16',[L-1,L+1,L+3,L+5],16)
    add('two64n',[L,L+2],64,256)
    add('four64n',[L-1,L+1,L+3,L+5],64,192)
    add('wide16',[L],16,192,c=.47)
    add('wide4',[L],4,60,c=.47)
    add('twowide16',[L,L+2],16,108,c=.47)
    add('tanh16',[L],16,208,'lntanh',.35)
    json.dump(args,open(f'results/refine{m[:1]}.json','w'),indent=1)
