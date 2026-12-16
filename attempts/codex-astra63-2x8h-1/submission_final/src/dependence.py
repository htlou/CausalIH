"""Experiments on off-target invariance, active donor dependence and
composition. Test the same group intervention with a paired donor."""
import json
def grid(m):
    q=m.startswith('q')
    L=22 if q else 15
    out=[]
    def add(tag,k=16,h=108,aux=1.,post=0.,factor=0.,view=0.,twins=0.,mode='lnres',ctrl=None,steps=2450,extra=''):
        ctrl=ctrl or (.36 if q else .25)
        out.append(f'{m} dep{tag} --n 16 --aug 48 --cache host8 --ls {L} {L+2} --k {k} --hid {h} --mode {mode} --aux {aux} --steps {steps} --bs 256 --lr .00065 --dlr .014 --vlr .0038 --control {ctrl} --macro .965 --matched .58 --mixed .15 --klw .38 --tvloss .94 --singlewt 1.2 --seed 155 --log 850 --factor {factor} --view {view} --twins {twins} --post {post} {extra}'.strip())
    add('baseline')
    add('constant',factor=.075)
    add('newcode',factor=.035,view=.6)
    add('paired',twins=-1.)
    add('contrast',twins=.22)
    add('strong',twins=.65)
    add('probe',twins=.24,factor=.04,post=.32)
    add('bigger',64,336,twins=.15,steps=3050)
    add('large',64,316,post=.13,factor=.045,view=.5,steps=3050)
    add('small',4,46,twins=.15,extra='--shared --ks 3 1 --curve 12 --dictionary 18',steps=2960)
    json.dump(out,open('results/dep_'+m[0]+'.json','w'),indent=1)
if __name__=='__main__':
    for m in ['qwen3-8b','llama3.1-8b']:grid(m)
