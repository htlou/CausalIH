# CausalIH — organizer repository

Author: Hantao Lou <hantaolou@berkeley.edu>

**Task:** *Discovering Compositional Causal Feature Structures in Language Model Alignment.*
The agent-facing statement is [`public/TASK.md`](public/TASK.md). This README is for organizers.

Reviewers, start with the one-pager (project page https://lab.htlou.com/CausalIH/, same content as `ONE_PAGER.pdf`), then [`PROPOSAL.md`](PROPOSAL.md) (OpenRSI template) and [`SUBMISSION.md`](SUBMISSION.md) (ALE task components, grading harness, scores, limitations).

```
causal-ih/
├── causalih/                  core library (public; identical copies go to Work and Judge)
│   ├── scm.py                 8-state SCM, oracle, truth table
│   ├── render.py              world -> prompt, late-bound codebook, sites, prefix-invariance check
│   ├── pairs.py               cross-world interchange pairs (single, joint, same-value controls)
│   ├── codec.py               declarative codec ops, separable decoders, budgets
│   ├── validate.py            strict artifact validator (judge-side safety)
│   ├── intervene.py           hooks: capture, interchange, full-vector patching
│   ├── evaluate.py            freeze cases (p0, p*), evaluate artifact (pI)
│   ├── metrics.py             F / C / S scoring, diagnostics
│   ├── train.py               starter training loop + exportable codecs (DAS, MLP, separable MLP)
│   ├── diagnostics.py         activation-patching scans
│   └── local_eval.py, validate_cli.py
├── public/                    Work-bundle sources: TASK.md, models.lock.json, schema/, baselines/, starter/
├── organizer/                 NEVER shipped to Work
│   ├── generators/            domains (6 public + 2 hidden), templates T1–T4, build_data.py
│   ├── hidden_templates/      hidden template families H1, H2
│   ├── evaluator/             clean_eval, calibrate_bounds, freeze, judge, act_fidelity
│   ├── reference/             sae_baseline.py (MIB "DBM + SAE" on public SAEs)
│   ├── benchmark_runner/      Dockerfile.work / Dockerfile.judge / run_attempt.sh, reference_baseline.sh, sae_job.sh
│   │   └── codex/             frontier-agent runner: Codex CLI attempt, supervision, scoring
│   └── build_release.py       data -> public bundle -> judge eval dir, with isolation check
├── tests/                     CPU tests (SCM, metrics, validator, decision-site rules, domains)
└── build/, dist/              generated
```

## Build a release

```bash
source ../.venv/bin/activate; export PYTHONPATH=$PWD
export CAUSALIH_HF_CACHES=/path/to/hf/hub          # where Qwen3-8B / Llama-3.1-8B-Instruct live
python -m pytest tests -q                           # CPU tests (~1 min)
python -m organizer.build_release data              # 4,096 worlds x 8 states, dev pairs (~2 min, 64 procs)
for M in qwen3-8b llama3.1-8b; do                   # GPU, ~15 min per model on one H100
  python -m organizer.evaluator.calibrate_bounds --model $M --worlds build/data/discovery.worlds.jsonl.gz --out build/bounds/$M.json
  python -m organizer.evaluator.freeze --model $M --data build/data --out build/cases
done
python -m organizer.build_release public            # dist/public  (+ isolation check)
python -m organizer.build_release judge             # dist/judge_eval
```

## Run the judge on a submission

```bash
python -m organizer.evaluator.judge --submission path/to/submission --eval-dir dist/judge_eval --out score.json
# or, isolated:  docker build -f organizer/benchmark_runner/Dockerfile.judge -t causalih-judge .
```

## Reference baselines and pilot

```bash
# train one baseline at all budgets and score it on dev with the judge code path
organizer/benchmark_runner/reference_baseline.sh qwen3-8b joint_das 24 decision 1200 development 0
# hidden splits (organizer only)
organizer/benchmark_runner/reference_baseline.sh qwen3-8b joint_das 24 decision 1200 hidden_iid,hidden_ood_templates,hidden_ood_domains 0
```
SAE baseline: `organizer/benchmark_runner/sae_job.sh qwen3-8b qwen-scope 24` (SAE weights from the HF cache).

## Run a frontier-agent attempt (Codex CLI)

```bash
GPUS=0,3 organizer/benchmark_runner/codex/run_codex_attempt.sh <attempt>   # 2 x H100, 8 h, 500 GB (TASK.md §6)
GPU=5 organizer/benchmark_runner/codex/score_attempt.sh attempts/<attempt>   # validate, hidden + dev judge, act_fidelity
```
The agent container sees only `dist/public` (read-only) and the two models (read-only). Its only egress is an allowlisting
proxy to its own model API. `supervise_attempt.sh` enforces the deadline and the disk cap; if the launcher dies, re-attach
with it. Use GPUs that no other job, including the organizer's own queues, will touch for the whole run.

`build/eval_pilot` holds symlinks to `build/{cases,bounds,data}` and the eval config. Pilot findings are in
[`PILOT_REPORT.md`](PILOT_REPORT.md), which is organizer-only.

The judge image pins torch 2.6.0 + transformers 4.57.6, the versions used to freeze the cases (recorded in
`eval_config.json`). A test of the judge container on a malicious, invalid submission passed: with
`--network none --read-only` and uid 1000, `src/` was never executed and the score was 0. The GPU path has run end to end
in the Harbor verifier container (`harbor/`): the oracle submission scored 0.109008, as on the host.

## Isolation model
* Work container: only `dist/public` (read-only) and a writable `/workspace/submission`. There are no organizer
  files, no hidden worlds or templates, no hidden domain names, and no frozen hidden cases.
  `build_release public` greps the bundle for hidden world IDs, domain names and template markers.
* Judge container: fixed `causalih/` and `organizer/evaluator/` plus `dist/judge_eval`. The submission is
  mounted read-only, and the network is disabled. Only `artifacts/**/manifest.json` and `features.safetensors` are
  read, after strict validation. `method.md` is copied into the record, and `src/` is never executed.

## Harbor task

`harbor/causal-ih/` is the task in Harbor format, generated from this repository by `harbor/build_task.py` and clean under
`harbor lint --select ALL`. The gated Llama weights are not in git: `harbor/prepare_models.py` puts both models into the
build context. See [`harbor/README.md`](harbor/README.md) for the mapping to the task design and how to run it.

## Project page

`docs/` is published at https://lab.htlou.com/CausalIH/ (login required) by `lab-sync`, which mirrors it every 5 min. The one-pager doc is the source: export it as Markdown to
`docs/one-pager.md` and as PDF to `ONE_PAGER.pdf`, then run `python3 scripts/build_site.py` (needs `markdown`).

## License

Code, data and documents in this repository: CC BY 4.0 (`LICENSE`). Model weights are not redistributed: Qwen3-8B is Apache-2.0 and Llama-3.1-8B-Instruct is under the Llama 3.1 Community License.
