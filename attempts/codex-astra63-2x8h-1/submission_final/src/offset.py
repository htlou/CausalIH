"""Qwen two-site layer shift with fixed training schedules. Run the late,
track and polish grid generators first."""
import json
if __name__=='__main__':
    rows=[]
    for grid,key in [('last','lastres64'),('track','trackpath'),('polish','polishmild')]:
        cfg=json.load(open(f'results/{grid}_q.json'))
        row=next(c for c in cfg if c.split()[1]==key)
        rows.append(row.replace(' '+key+' ',' offset'+key+' ').replace('--ls 22 24','--ls 23 25'))
    json.dump(rows,open('results/offset_q.json','w'),indent=1)
