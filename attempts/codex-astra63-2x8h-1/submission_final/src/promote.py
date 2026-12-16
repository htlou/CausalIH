"""Copy just the validated weight and manifest files for one experiment."""
from causalih.validate import load_and_validate
from causalih.models import load_lock,model_info
import sys,os,json,shutil,tempfile

def promote(m,tag,k,budgets,root='submission'):
    src=f'results/{tag}/{m}/k{k}'
    info=model_info(load_lock(),m)
    # Some experiments use an intermediate number of latent coordinates.
    # The actual budget is always one of the four public values.
    man=json.load(open(src+'/manifest.json'))
    if man['budget'] in (4,16,64,256):
        load_and_validate(src,info,m,man['budget'])
    for b in budgets:
        dest=f'{root}/artifacts/{m}/k{b}'
        with tempfile.TemporaryDirectory(dir='results') as tmp:
            man['budget']=b
            json.dump(man,open(tmp+'/manifest.json','w'),indent=1)
            shutil.copyfile(src+'/features.safetensors',tmp+'/features.safetensors')
            load_and_validate(tmp,info,m,b)
            os.makedirs(dest,exist_ok=True)
            for f in ('features.safetensors','manifest.json'):
                os.replace(tmp+'/'+f,dest+'/'+f)
        print('placed',m,tag,b)
if __name__=='__main__':
    promote(sys.argv[1],sys.argv[2],int(sys.argv[3]),list(map(int,sys.argv[4:])) or [int(sys.argv[3])])
