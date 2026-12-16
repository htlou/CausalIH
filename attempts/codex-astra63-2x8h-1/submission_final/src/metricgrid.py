"""Covariance estimates from the repeated factorial design. Match runs to
isolate the effect of scaling the input map before training the readout."""
import json
def grid(m):
    q=m.startswith('q')
    L=22 if q else 15
    rows=[]
    def run(tag,weight,k=16,h=106,aux=1.,steps=2860,angle=.065,primary=1.,extra=''):
        ls=f'{L} {L+2}'
        c=.37 if q else .26
        line=f'{m} metric{tag} --n 16 --aug 48 --cache host8 --ls {ls} --k {k} --mode lnres{weight} --hid {h} --steps {steps} --bs 224 --lr .00064 --dlr .014 --vlr .0037 --aux {aux} --klw .36 --tvloss .95 --control {c} --macro .98 --matched .55 --mixed .14 --singlewt 1.36 --primary {primary} --angle {angle} --seed 871 --log 800 {extra}'
        rows.append(line.strip())
    for f in ['','decorfull','decorstyle','decorrepeat','predict','predicthard','metric','metricmild']:
        run(f or 'base',f)
    for f in ['decorstyle','predict','metricmild']:
        run('small'+f,f,4,46,aux=1.18,angle=.0,extra='--shared --curve 16 --dictionary 18 --ks 3 1')
    for f in ['decorstyle','predict','metricmild']:
        run('big'+f,f,64,330,aux=1.,steps=3500)
    json.dump(rows,open('results/metric_'+m[0]+'.json','w'),indent=1)
if __name__=='__main__':
    for m in ['qwen3-8b','llama3.1-8b']:grid(m)
