"""Match the residual-MLP reglarge runs in reggrid.py while varying just
one training signal to improve the permission dependence test."""
import json
for suffix in 'ql':
    runs=json.load(open('results/reg_'+suffix+'.json'))
    base=next(c for c in runs if c.split()[1]=='reglarge')
    out=[]
    for tag,flag in [('twins','--twins .35'),('untied','--factor .08'),('post','--post .45'),
                     ('angle','--angle .10'),('together','--twins .20 --post .25 --factor .05')]:
        out.append(base.replace(' reglarge ',' match'+tag+' ')+' '+flag)
    json.dump(out,open('results/match_'+suffix+'.json','w'),indent=1)
