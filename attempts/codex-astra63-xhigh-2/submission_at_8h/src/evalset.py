"""Screen saved artifacts on the dev set and the dev appendix stress test."""
from diagnose import *
from collections import Counter
def evaluate(key,specs,variant='shift',gains=(1.,)):
    first,specs=parse_specs(key,specs)
    tail=Tail(key,first)
    for split in variant.split(','):
        dev=Dev(key,first,variant=split,early=os.getenv('EARLY',''))
        print(timestr(),split,Counter(c['label'] for c in dev.cases))
        for root,k,path in specs:
            for gain in gains:
                dest=(f'runs/final_{key}_{k}_' if root=='submission' else path+'/')+split+('' if gain==1. else str(gain))
                rep=dev.ev(tail,dev.sites(root,k,gain),save=dest+'.npy')
                print(timestr(),root,k,gain,brief(rep))
                json.dump(rep,open(dest+'.json','w'),indent=1)
        del dev

if __name__=='__main__':
    key=sys.argv[1]
    evaluate(key,sys.argv[2:],os.getenv('SPLIT','shift'),list(map(float,os.getenv('GAINS','1.0').split(','))))
