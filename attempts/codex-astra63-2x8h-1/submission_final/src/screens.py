import json
for m in ['qwen3-8b','llama3.1-8b']:
    q=m.startswith('qwen');n=4 if q else 3
    ls=[24,26,23,28,22,31,25,21] if q else [17,19,15,21,16,23,26,14]
    args=[]
    for l in ls:
        for variant in ['ln','linear']:
            hid=128 if variant=='ln' else 0
            args.append(f'{m} layer{l}_{variant} --n {n} --ls {l} --k 16 --mode {variant} --hid {hid} --steps 450 --log 150 --cache cuda')
    json.dump(args,open(f'results/screen{m[:1]}.json','w'),indent=1)
