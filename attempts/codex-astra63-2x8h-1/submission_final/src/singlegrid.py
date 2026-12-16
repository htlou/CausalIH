"""Use full.py first. Only one-variable interventions in training."""
import json
for a in 'ql':
    configs=json.load(open('results/abl_'+a+'.json'))
    subset=[c.replace(' abl',' single')+' --singles' for c in configs if c.split()[1] in ['ablaux2','ablaux2l']]
    json.dump(subset,open('results/single_'+a+'.json','w'),indent=1)
