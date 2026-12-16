"""Tabulate saved experiments."""
import glob,json,os,sys
def entries(g,pattern='*',file='fit'):
    for f in sorted(glob.glob(f'runs/{pattern}/artifacts/{["qwen3-8b","llama3.1-8b"][g]}/k*/{file}.json')):
        obj=json.load(open(f))
        yield f.split('/')[1],obj
def show(g,pattern):
    print(g,'id                  n   k  layers           S     F1     F2     C    same   keep   binary action match off')
    for name,res in sorted(entries(g,pattern),key=lambda v:v[1]['dev']['S'],reverse=True):
        a=res['config']
        s=res['dev']
        vec=[s[k] for k in ['S','F_single','F_joint','C','C_same','C_keep']]
        cells={k:z['F'] for k,z in s['cells'].items()}
        binary=[v for k,v in cells.items() if 'action' not in k]
        action=[v for k,v in cells.items() if 'action' in k]
        match=[]
        off=[]
        for k,v in cells.items():
            sw,r=k.split('|')
            if r=='action':continue
            (match if {'perm_A':'P_A','perm_B':'P_B','authority':'H'}[r] in sw else off).append(v)
        vec.extend(sum(y)/len(y) for y in [binary,action,match,off])
        print(f"{name:<18s} {a['n']:4} {a['k']:3} {a['layers']:<13s}",' '.join('%6.4f'%z for z in vec))
if __name__=='__main__':
    for g in range(2):show(g,sys.argv[1] if len(sys.argv)>1 else '*')
