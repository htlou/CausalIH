# CausalIH as a Harbor task

`causal-ih/` is the task in [Harbor](https://github.com/harbor-framework/harbor) format (schema 1.4). It is generated from
this repository by `build_task.py`, so it cannot drift from the organizer code. It passes `harbor lint --select ALL`.

```
causal-ih/
├── task.toml              resources, network policy, separate verifier, artifact hand-off
├── instruction.md         public/TASK.md plus a short header on paths and resources
├── environment/
│   ├── Dockerfile         torch 2.6.0+cu124, transformers 4.57.6 (the freeze environment), base image pinned by digest
│   ├── task/              the agent bundle (dist/public); mounted nowhere else
│   └── models/            NOT in git: the two locked models in HF cache layout (prepare_models.py)
├── solution/solve.sh      oracle: copies the frozen joint DAS artifacts (solution/artifacts) into the submission
└── tests/
    ├── test.sh            runs the fixed judge on the hidden splits, writes /logs/verifier/reward.json
    ├── judge/             causalih/, organizer/evaluator/, models.lock.json
    └── eval/              dist/judge_eval: frozen hidden cases, bounds, eval_config
```

## How it maps to the task design

| Task design (SUBMISSION.md) | Harbor |
|---|---|
| Work: 2 × H100, 8 h, 500 GB, 48 CPU, 384 GB RAM | `[environment]` gpus, cpus, memory_mb, storage_mb; `[agent] timeout_sec = 28800` |
| No network except the agent's model API | `[agent] network_mode = "allowlist"`, empty list: Harbor adds only the installed agent's inference host. The `public` baseline is used only while Harbor installs the agent |
| Agent sees only the public bundle and read-only weights | `/task` and `/models` are root-owned; the agent runs as uid 1000 (`[agent] user = "agent"`) and writes under `/workspace` |
| Judge isolated, hidden data never in Work | `[verifier] environment_mode = "separate"`; `tests/` (judge + hidden data) is uploaded only to the verifier container, which has no network |
| Judge reads only the declarative artifacts | `artifacts = ["/workspace/submission"]` is the only hand-off; the judge validates `manifest.json` / `features.safetensors` and never runs `src/` |
| Score in [0, 1]; grader failures are errors, not zeros | `reward.json`: `reward` = official gated score / 100, plus `causal_score` and `mean_precision`; `test.sh` exits non-zero without a reward if the judge fails |
| Reference solution, no training | `solution/solve.sh` copies the frozen joint DAS artifacts (hidden-split score 0.109) |

## Build and run

The Llama 3.1 weights are gated, so they are never committed or put in a public image. Whoever builds the image
supplies them:

```bash
python3 harbor/build_task.py                                  # regenerate causal-ih/ (keeps environment/models/)
HF_TOKEN=... python3 harbor/prepare_models.py                 # or: --from /path/to/hf/hub (hard-links if possible)
harbor run -p harbor/causal-ih -a oracle                      # reference solution end to end
harbor run -p harbor/causal-ih -a <agent> -m <model>          # a frontier-agent attempt
```

The verifier needs one H100 for about 2.2 h (inference only). Harbor's local Docker provider requests GPUs by count
and takes the lowest-numbered cards. On a shared host, `verify_local.sh` runs the same verifier on a pinned card
against a collected submission:

```bash
harbor run -p harbor/causal-ih -a oracle --override-gpus 0 --disable-verification   # build, sandbox, solve, hand-off
GPU=5 harbor/verify_local.sh <trial>/artifacts/workspace/submission out/verify
```
