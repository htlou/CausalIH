"""Marginal diagnostics of interventions on development prompts."""
import json,sys,os
import numpy as np
from prepare import cases
from causalih.scm import READOUTS,VARIABLES
from causalih.metrics import tv,fidelity
def audit(m,pth):
    cs=cases(m);pi=np.load(pth)
    p=np.array([c['p0'] for c in cs]);s=np.array([c['ps'] for c in cs])
    for r in READOUTS:
        print(r,'F chg  same_error  keep_error  avg_TVchg  avg_move  same_move_ratio')
        for g in ['H','P_A','P_B','H+P_A','H+P_B','P_A+P_B']:
            def idx(label):return np.array([c['readout']==r and '+'.join(c['vars'])==g and c['label']==label for c in cs])
            a,b,c=map(idx,['change','same','keep'])
            F=fidelity(pi[a],p[a],s[a])
            av=lambda x:tv(pi[x],p[x]).mean()
            print('%8s'%g,*('%.2f'%v for v in (F,av(b),av(c),tv(p[a],s[a]).mean(),av(a),av(b)/av(a))))
if __name__=='__main__':audit(sys.argv[1],sys.argv[2])
