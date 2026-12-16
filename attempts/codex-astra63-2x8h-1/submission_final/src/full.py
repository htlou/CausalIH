"""Controlled factorial experiments. Use with sweep.py."""
import json
def experiment(m,aug,run):
    q=m.startswith('qwen')
    a=22 if q else 15
    s=[a];d=[a,a+2];m3=[a-1,a+1,a+3];m4=[a-1,a+1,a+3,a+5]
    cmds=[]
    def add(tag,ls,k=16,hid=0,aux=0,mode=None,cv=0,ext='',steps=1450,c=.34,kl=.40,p=.68,mix=.18,bs=192,seed=17,lr=.00065):
        opts=f"--control {c} --macro .90 --tvloss .90 --matched {p} --mixed {mix} --klw {kl} --aux {aux} --seed {seed} --lr {lr} --dlr .018 --vlr .004"
        cmds.append(f"{m} {run}{tag} --n 16 --aug {aug} --ls {' '.join(map(str,ls))} --k {k} --mode {mode or ('ln' if hid else 'linear')} --hid {hid} --curve {cv} --steps {steps} --bs {bs} --log 500 --cache host8 {opts} {ext}")
    if run in ('base','add'):
        aux=.6 if q else .35
        add('anch',d,16,108,aux)
        add('deep',d,64,364,aux)
        add('compact',[a+1,a+3] if q else d,4,22,.5 if q else .06,cv=6,ext='--ks 3 1')
        add('four',m4,64,209,aux)
        add('three',m3,16,78,aux)
        add('widemlp',d,64,360,0.)
        add('high',m4,128,384,aux)
        add('wide',d,128,768,aux)
        add('switch',d,16,108,aux,mode='lntanh',ext='--allaux')
        add('curve',s,4,44,.7,cv=6)
    elif run=='abl':
        common=dict(steps=1100,bs=160)
        add('lin',s,**common)
        add('mlp',s,16,192,**common)
        add('lin2',d,**common)
        add('mlp2',d,16,108,**common)
        add('dasa',s,mode='das',lr=.0012,**common)
        add('aux2',d,16,108,.50,**common)
        add('aux2l',d,16,0,.50,**common)
        add('aux4',s,4,44,.50,**common)
        add('curve4',s,4,44,.50,cv=6,**common)
    elif run=='fold':
        for name,field,vals in [('tpl','template_family','T2,T3'),('dom','domain','database,file_management,calendar')]:
            for l,hid in [('lin',0),('nl',108)]:
                add(name+l,d,16,hid,.55,ext=f'--holdout {field}={vals}',steps=1100,bs=160)
    json.dump(cmds,open(f'results/{run}_{m[0]}.json','w'),indent=1)
if __name__=='__main__':
    for m in ['qwen3-8b','llama3.1-8b']:
        for run in ['base','add','abl','fold']:experiment(m,12 if run=='add' else 0,run)
