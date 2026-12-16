"""Explore the tradeoff between natural trajectory and output behaviour
using the same initializations and discovery draws as unregularized models.
Run lategrid.py first. All experiments here use all four presentations."""
import json
def grid(letter):
    base={}
    for name in ['last','small']:
        for cmd in json.load(open(f'results/{name}_{letter}.json')):
            base[cmd.split()[1]]=cmd
    runs=[]
    def add(tag,original,weight,where='trajectory'):
        runs.append(base[original].replace(' '+original+' ',' track'+tag+' ')+f' --{where} {weight}')
    add('first','lastres64',.08,'angle')
    add('path','lastres64',.08)
    add('small','smallaux' if letter=='q' else 'smallcore',.075)
    add('base','lastmlp',.09)
    add('gated','lastgated',.065)
    add('wide','lastres96',.12)
    add('gate16','lastg16',.04)
    add('strong','lastres64',.27)
    json.dump(runs,open(f'results/track_{letter}.json','w'),indent=1)
if __name__=='__main__':
    for letter in 'ql':grid(letter)
