# Replaying the experiments

Use a fresh working directory on the supplied image, with the submission at `submission/`, the public Python modules and data at `/task`, and the two frozen model revisions in the provided cache. The scripts use PyTorch, NumPy, safetensors and transformers from the image. No network access or updates to the base models are needed. Run from the working directory, outside the submission folder.

## Rebuild the selected artifacts

```bash
export PYTHONPATH="$PWD/submission/src:/task:$PYTHONPATH"
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUTF8=1
mkdir -p results
python submission/src/replay.py qwen3-8b all
python submission/src/replay.py llama3.1-8b all
python -m causalih.validate_cli reproduced
```

Each call uses one visible GPU. The `all` command runs `prepare`, `train` and `package` in order. To resume, choose a step as the second argument. The run assumes a fresh cache for the prepare step. Results are saved by experiment name and a run with an existing `dev.json` is skipped. `selection.json` gives the training configuration and the recipe for each budget. The actual submitted artifacts are the fixed weights. Retraining can vary numerically with device, batch shapes and GPU kernels.

For the official local evaluation of the provided artifacts, set `m` to the desired model and run

```bash
python -m causalih.local_eval --model "$m" --submission submission --out "results/local_$m.json"
```

## Files used during fitting

* `prepare.py` constructs the original factorial blocks `d00` through `d15` and the development inputs. Each training block contains 128 worlds × 8 states × 4 readouts. `augment.py` constructs blocks `a00` through `a15` and `reformat.py` constructs `b` blocks with varied context layouts. `reletter.py` constructs the `c` blocks using new random response codes on original prompts. Later blocks are built only when needed.
* `extract.py` implements branched prefill and attention compression. `stream.py` uses the same computation with layer groups staged separately. `disk8.py` packs training key and value arrays for shared use by multiple jobs. Its `--prune` option deletes the redundant training KV files after a checked copy. The replay script compacts the training residuals to the layers used for fitting, except for the first block. After four full passes, `common.py "$m"` optionally writes a shared, bitwise-checked copy of the two most frequently used layers to reduce host memory use during repeated sweeps. `extend.py` writes additional training chunks directly in this representation.
* `design.py` samples the interchange pairs. `features.py` implements the trainable encoders, decoders and export. `fit.py` uses the cached differentiable suffix in `tail.py`. `sweep.py` runs many configurations sharing the same frozen weights and training data. Use `sweep.py` for configurations with `--cache host8`. `promote.py` validates and copies just the artifact files. `combine.py` can join several sets of weights into one codec whose group changes add before norm clipping. It checks the compiled decoder output against the sum of the original reconstructions.
* `results/<experiment>/<model>/k<dimensions>/` contains the candidate, search configuration, approximate predictions `p.npy` and development metrics `dev.json`. These are working files and unnecessary for evaluation. Only public discovery data enters gradient updates.

## Extra analyses

After preparing a model's data, run the following as desired. Commands that use both models' results are indicated below. Keep `m` set to the model name and `letter` to `q` or `l`.

```bash
s=submission/src
python "$s/probe.py" "$m" 1 pre
python "$s/patchscan.py" "$m" 144 4
python "$s/full.py"
python "$s/singlegrid.py"
python "$s/equal.py"
for run in abl fold base add single equal
do
    python "$s/sweep.py" "results/${run}_${letter}.json"
done
python "$s/compose.py" "$m"
python "$s/holdout.py" "$m" "results/foldtplnl/$m/k16/p.npy" template_family=T2,T3
python "$s/holdout.py" "$m" "results/folddomnl/$m/k16/p.npy" domain=database,file_management,calendar
python "$s/variant.py" prepare "$m"
python "$s/variant.py" run "$m" 16
python "$s/stress.py" "$m" 'add*' 'base*' 'reg*' 'scale*' 'vary*' 'geo*' 'share*' 'broad*'
python "$s/checks.py" targets "$m" 28
python "$s/checks.py" "$m" submission "results/diag_${letter}"
python "$s/anchors.py" "$m" "submission/artifacts/$m/k64"
python "$s/strata.py" "$m" "submission/artifacts/$m/k64" "results/diag_${letter}_k64_main.npy"
python "$s/compose.py" "$m" "results/diag_${letter}_k64_main.npy"
python "$s/panel.py" prepare "$m"
python "$s/panel.py" test "$m"
python "$s/factorial.py" "$m"
python "$s/prototypes.py" "$m"
python "$s/reserve.py" prepare "$m"
python "$s/reserve.py" run "$m"
python "$s/reserve.py" test "$m" submission
```

Run `paired.py` once both models have results for the ablation and matched augmentation runs. `architectures.py`, `reggrid.py`, `sharegrid.py` and `campaign.py` generate the additional search lists. Runs with 32 augmented chunks need all three passes over discovery. To complete a partially populated training cache, generate remaining prompts with `augment.py "$m" 16` and `reformat.py "$m"` and then run `extend.py "$m" 48`. For the fourth pass add `reletter.py "$m"` and run `extend.py "$m" 64`. Use these steps before running experiments that go beyond the cache prepared by `replay.py`. Prepacking is optional for small pilots. Some early exploratory scripts use full BF16 KV data, which can be generated from the prompt files with `extract.py` before pruning.

The following commands reproduce the donor sensitivity comparisons with candidates from the exploratory sweep, using the same public inputs previously prepared. The angular reward comparison uses both models. The paired donor training comparison uses Llama.

```bash
python "$s/reggrid.py"
python "$s/sharegrid.py"
python "$s/matched.py"
for run in reg share
do
    python "$s/sweep.py" "results/${run}_${letter}.json"
done
python "$s/panel.py" test "$m" "results/reglarge/$m/k64"
python "$s/prototypes.py" "$m" "results/reglarge/$m/k64" "results/sharedict/$m/k4"
python "$s/sweep.py" "results/match_${letter}.json"
python "$s/subspace.py" "$m"
if [ "$letter" = l ]
then
    python "$s/panel.py" test "$m" "results/matchtwins/$m/k64"
fi
```

The counterbalanced analysis trains on each of the two complementary halves. It needs the original `fold` results and three passes over discovery. For both the replication and transfer summaries run

```bash
python "$s/equal.py" "$m"
python "$s/campaign.py"
python "$s/crossfold.py"
for run in general counter standard fresh
do
    python "$s/sweep.py" "results/${run}_${letter}.json"
done
python "$s/crossfold.py" "$m"
```

`lategrid.py` generates `latent`, `last` and `small`. `dependence.py`, `metricgrid.py` and `rolegrid.py` generate `dep`, `metric` and `role`. After generating the late grids, run `trackgrid.py` and `compactgrid.py` for `track` and `compacted`. The last gated and whitening combinations are generated by `polish.py` into `polish`. Each list can be run individually with `sweep.py` as above. `warm.py` provides repeated-presentation signed pretraining and `geometry.py` provides input transformations. Use `gain.py "$m" tag1 tag2` to assess a range of decoder gains and `inspect_run.py "$m" results/inspect results/tag1/"$m"/k64 results/tag2/"$m"/k64` to run diagnostics on candidates before packaging. Substitute the actual experiment tags and coordinate counts. For the rewritten-prompt score of a packaged artifact after preparing `v`, run `python "$s/reserve.py" test "$m" submission v` or use `stress.py` directly on individual candidates.

The separate Llama question-end test uses the first discovery block in BF16. If it has been pruned, regenerate its KV first. It writes alternate submissions only under `results`.

```bash
m=llama3.1-8b
python "$s/stream.py" "$m" --splits d00
python "$s/question.py" prepare d00
python "$s/question.py" fit
for tag in qlin qnl qgate
do
    python -m causalih.local_eval --model "$m" --submission "results/$tag" --budgets 16 --max-worlds 128 --out "results/$tag.json"
done
python "$s/qcheck.py" qnl
```

For the controlled trajectory analysis and the four-corner donor experiment use the prepared caches, the regularization grids and the ablation outputs above. The first comparison needs four full training presentations.

```bash
python "$s/lategrid.py"
python "$s/trackgrid.py"
for run in last track
do
    python "$s/sweep.py" "results/${run}_${letter}.json"
done
python "$s/inspect_run.py" "$m" "results/path_${m}" results/{lastres64,trackfirst,trackpath}/"$m"/k64
python "$s/quartets.py"
python "$s/sweep.py" "results/quartet_${letter}.json"
python "$s/factorial.py" "$m" results/{ablaux2,singleaux2}/"$m"/k16 results/{reglarge,quartetall,quartetfit,quartethigh}/"$m"/k64
```

For full forward checks on the two controlled architecture comparisons, after the `abl` runs, execute the following from the same working directory.

```bash
python - "$m" <<'PY'
import sys
from promote import promote
for suffix, names in [('a', ['ablaux4','ablaux2l']), ('b', ['ablcurve4','ablaux2'])]:
    for k, name in zip([4,16],names):
        promote(sys.argv[1],name,k,[k],root='results/reference_'+suffix)
PY
for suffix in a b
do
    python -m causalih.local_eval --model "$m" --submission "results/reference_$suffix" --budgets 16,4 --out "results/ref_${m}_${suffix}.json"
done
```

`offset.py` generates `offset_q` from the existing `last`, `track` and `polish` lists. Run it before repeating the layer shift study. `layergain.py` accepts a model name and results directories of two-site models. It checks perturbations of individual site gains on the two public selection distributions.

For full-model activation diagnostics the following command rerenders the public change cases. It uses the public interchange function with observation hooks that leave the outputs unchanged. Running `checks.py` first also allows direct comparison with the cached replay.

```bash
python "$s/trajectory.py" "$m" submission 48
```

After preparing the donor panel and the full-forward activation diagnostics, run the overlap analysis and the ablation of the later read.

```bash
python "$s/errors.py" "$m"
python "$s/feedback.py" "$m" submission
```

For a layer-by-layer check of propagation and the effect of final RMS normalization at budgets 64 and 256, use the optional profile mode. This writes separate results.

```bash
python "$s/trajectory.py" "$m" submission 48 profile
```

To evaluate the frozen rewrite cases with full intervened model forwards, run the following after the `variant.py` and `reserve.py` preparation and clean runs. The script uses the public evaluator with the same world transformations and the frozen clean distributions saved earlier. Use a fresh results directory for this step when changing artifacts because the script resumes using saved predictions.

```bash
python "$s/stress_full.py" "$m" submission
```

To vary the donor and recipient formats independently, run the following after the full rewrite evaluations. This reuses the saved predictions for pairs where both prompts were rewritten. It computes the other three conditions at budget 64 with the public evaluator and bootstraps the paired scores on their shared cases.

```bash
python "$s/crossformat.py" "$m" submission
```
