# Starter kit

Everything here is optional; modify or replace freely. Run from the bundle root (`/task`) or set `PYTHONPATH`.

```bash
# 0. sanity: render one prompt and look at the sites
python starter/show_prompt.py --model qwen3-8b --world dev-00000 --state A10 --readout action

# 1. where does information about each variable flow?  (full-vector activation patching)
python -m causalih.diagnostics --model qwen3-8b --worlds development/development.worlds.jsonl.gz \
    --out scan.json --max-worlds 64 --layer-stride 2 --mode within

# 2. a reference method (joint DAS at one site), all four budgets
python baselines/run_baseline.py --model qwen3-8b --method joint_das --layer 18 --position ctx_end \
    --worlds discovery/discovery.worlds.jsonl.gz --bounds bounds/qwen3-8b.json --out /workspace/submission

# 3. evaluate exactly like the judge, on the development split
python -m causalih.local_eval --model qwen3-8b --submission /workspace/submission --split development
python -m causalih.validate_cli /workspace/submission
```

`causalih/train.py` contains the interchange training loop (`train_codec`). It supports multiple
sites, arbitrary `TrainableCodec`s and joint swaps, and `export_artifact` writes a valid manifest.
