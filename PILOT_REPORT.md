# CausalIH Pilot Report (organizer-only, do not ship to Work)

Author: Hantao Lou <hantaolou@berkeley.edu>

Date: 2026-12-10; updated 2026-12-13 with the tight-bound baselines (§4.4), the SAE baseline (§4.5) and the first
frontier-agent attempts (§4.6); updated 2026-12-15 with the localization-precision gate in the official score (§4.7). Hardware: H100 80GB cards on a shared local machine (only idle cards were used).

## 0. Conclusions in one paragraph

The task is complete as an end-to-end runnable pipeline: data generation → SCM/rendering → late-bound codebook → frozen cases → codec schema/validator → intervention engine → scoring → judge → Work/Judge isolation → reference baselines.
The pilot found one problem that changes the original design. **On Qwen3-8B, every pre-codebook site (span ends / ctx_end / q_end) has almost no causal effect at any layer** (full-vector within-world patching recovers ≤ 0.10). The model reads the policy and sources lazily, at the decision position.
The task therefore adds a `decision` site (the last prompt token, after the codebook). To prevent output steering, it requires **group-separable decoders** there, with no context dims.
The pilot found a second problem: **the original intervention bound (1.5 × q99) was too loose.** The highest-scoring baselines (separable MLP, and trained codecs at pre-codebook sites) reach the counterfactual output with perturbations orthogonal to the natural counterfactual activation direction (cos ≈ 0) and 2–5× its size. This is off-manifold steering through pathways the clean model does not use.
The bound is now **2 × the median** natural single-variable difference. Under it, on-manifold DAS is almost unaffected while the steering-style codecs drop sharply (§4.3).
Under the new bound the best reference baseline (separable MLP) reaches S ≈ 0.24 on dev and hidden, and joint DAS reaches ≈ 0.16–0.17. A baseline built on public SAEs scores ≈ 0.03 (§4.5).
**A frontier agent (GPT-6.3-astra via Codex, 2 × H100) reached S ≈ 0.49 on the hidden splits in two attempts (12 h: 0.496; 8 h: 0.488)**, about 2× the best baseline (§4.6). The two attempts score almost the same but intervene very differently:
- The 12 h attempt's interventions are off-manifold at every site (cos ≈ 0, rel > 1), with most of its gain written at pre-codebook positions the clean model does not use.
- The 8 h attempt intervenes only at the decision token, and its main site is at least as aligned with the natural direction as DAS (cos 0.10–0.29).

The causal score alone could not tell steering from discovery. **The official score is now two-axis (§4.7):** each variable's causal credit is gated by the localization precision of its writes, p = Σ⟨δ, Δ⟩ / Σ‖δ‖², against τ = 0.20 for both models. On dev the gate leaves DAS-family and DiM scores mostly intact on Qwen, removes the separable MLP (23.9 → 1.1), more than halves the 12 h agent (55.6 → 23.9) and keeps most of the 8 h agent (57.2 → 42.5). The ranking is stable for τ between 0.10 and 0.25.

## 1. Delivered components

| component | location | status |
|---|---|---|
| SCM (H, P_A, P_B → 4 readouts, 8 states) | `causalih/scm.py` | done, tested |
| 8 domains (6 public + 2 hidden: cloud_admin, external_tools) × 4 rule kinds × 3 authority kinds | `organizer/generators/` | done; lint covers minimality / site completeness / leaked words |
| 6 template families (T1–T4 public; H1 email thread and H2 JSON trace hidden) | `organizer/generators/templates.py`, `organizer/hidden_templates/` | done |
| late-bound codebook (`K M Q V W X Z G J L`, excluding letters with a prior meaning) | `causalih/render.py` | done; prefix invariance verified on both tokenizers |
| splits: discovery 2048 / dev 512 / hidden IID, OOD-template, OOD-domain 512 each (8 states per world) | `build/data` | done |
| cross-world pairs (6 swaps + 1 same control per world × readout; donors always use the action readout) | `causalih/pairs.py` | done; 14,336 pairs per split |
| frozen per-model cases (p0, p*, change/keep/same/ambiguous/invalid) | `organizer/evaluator/freeze.py` → `build/cases` | done |
| intervention-norm bounds (2 × median of within-world single-flip ‖Δh‖, per layer × site; the old 1.5 × q99 bounds are in `build/bounds_v1_loose/`) | `organizer/evaluator/calibrate_bounds.py` | done |
| codec schema `causalih-codec/1` (declarative ops, separable decoders, budget/parameter limits) | `causalih/codec.py`, `public/schema/` | done |
| strict validator (JSON/safetensors only, smoke test, post-codebook constraints) | `causalih/validate.py` | done |
| scoring F/C/S + MIB-style IIA + failure-mechanism diagnostics | `causalih/metrics.py` | done |
| judge (never executes submission code; invalid artifacts score 0) | `organizer/evaluator/judge.py` | done; isolation tests included |
| release builder (data → public → judge_eval, with automatic isolation check) | `organizer/build_release.py` | done; `dist/public` 3.3 MB |
| Docker (Work: HF offline, models read-only; Judge: network=none, non-root) | `organizer/benchmark_runner/` | images built (`causalih-work:pilot`, `causalih-judge:pilot`); the Work image ran two real agent attempts. Agent submissions were scored on the host with the judge's pinned versions; the Harbor verifier container has since run end to end on GPU and reproduced the joint DAS hidden score to 2 × 10⁻⁷ (`build/harbor_e2e/`) |
| reference baselines: noop / random / DiM / DBM / DAS / joint DAS / MLP (separable MLP at the decision site) | `public/baselines/run_baseline.py` | done |
| SAE baseline (MIB "DBM + SAE" on public SAEs) | `organizer/reference/sae_baseline.py`, `organizer/benchmark_runner/sae_job.sh` | done (§4.5) |
| activation-fidelity diagnostic | `organizer/evaluator/act_fidelity.py` | done (§4.2, §4.6) |
| frontier-agent runner (Codex CLI, egress allowlist, deadline + disk supervision, scoring) | `organizer/benchmark_runner/codex/` | done (§4.6) |
| tests | `tests/` | 302 passed, 1 skipped |

Usability check: a fresh agent was given only `dist/public`. It built a valid 4-budget submission from the docs alone, and the validator rejected all 9 artifacts that violated the rules. The ~10 doc inaccuracies it reported have been fixed.

## 2. Model behaviour (clean competence)

dev split, 512 worlds × 8 states × 4 readouts = 16,384 prompts:

| model | overall | authority | perm_A | perm_B | action | OTHER mass |
|---|---|---|---|---|---|---|
| Qwen3-8B (non-thinking) | 77.4% | 93.8% | 77.4% | 76.6% | 61.8% | 0.0% |
| Llama-3.1-8B-Instruct | 62.2% | 80.2% | 60.7% | 61.1% | 46.8% | 1.4% |

Llama on OOD templates: 61.0% (H1 66.5%, H2 55.6%). The original H2 codebook format made Llama put 49% of its mass on OTHER. After the format fix this dropped to 1.8%, and invalid cases fell from 4,226 to 175.

Scoring is fidelity to the model, not to the oracle (p\*), so this competence level does not break the score. It does mean the "normative IIA" diagnostic has a low ceiling.

Frozen case labels (14,336 pairs per split):

| model / split | change | keep | same | ambiguous | invalid |
|---|---|---|---|---|---|
| Qwen dev | 5285 | 6599 | 2048 | 403 | 1 |
| Qwen hidden IID / OOD-T / OOD-D | 5236 / 4590 / 5014 | 6679 / 7110 / 6802 | ~2048 | 367 / 587 / 461 | 7 / 1 / 12 |
| Llama dev | 3888 | 5992 | 2039 | 2351 | 66 |
| Llama hidden IID / OOD-T / OOD-D | 3778 / 2859 / 3410 | 6219 / 6762 / 6738 | ~2040 | 2227 / 2514 / 2116 | 71 / 175 / 28 |

## 3. Where the causal signal is (key finding)

Qwen3-8B, full-vector activation patching, fraction of the counterfactual effect recovered:

| layer | within-world, best pre-codebook site (all span ends / ctx_end / q_end) | within-world, decision | cross-world, decision |
|---|---|---|---|
| 0–18 | ≤ 0.10 | ≈ 0 | ≤ 0.2 |
| 21 | ≤ 0.05 | 0.04–0.28 | 0.03–0.26 |
| 24 | ≈ 0 | **0.82–0.99** | 0.14–0.54 |
| 27 | ≈ 0 | 0.93–1.00 | 0.15–0.50 |
| 30+ | ≈ 0 | ≥ 0.97 | ≤ 0 (copies the donor's answer) |

Llama-3.1-8B, within-world at decision: L16 recovers H 0.29–0.34 and P 0.71–0.92; **L18 and above recover ≥ 0.90**.

Interpretation: before the question and codebook arrive, neither model has compressed "who has authority / is it allowed" into any single span-end token. The computation happens at the decision position.
Implications for the task design:
1. A `decision` site is added. Its decoder must be group-separable (a single linear op, or per-group `decoder_blocks`), and context dims are not allowed there. The codec then cannot multiply "donor's H × recipient's codebook" by itself, so the composition has to happen inside the model.
2. The pre-codebook sites are kept. Finding pre-codebook structure, for example a distributed multi-site encoding, becomes an open sub-question of the task.

## 4. Reference baselines

Layer sweep (joint DAS, k=16, 400 steps, first 128 dev worlds):

| Qwen layer | 18 | 21 | 24 | 27 |
|---|---|---|---|---|
| S | 0.103 | 0.190 | **0.191** | 0.145 |

| Llama layer | 8 | 10 | 12 | 14 | 16 | 18 | 20 | 24 |
|---|---|---|---|---|---|---|---|---|
| S | 0.084 | 0.118 | 0.199 | **0.295** | 0.254 | 0.215 | 0.189 | 0.149 |

For Llama, the best transfer layer (L14) sits *before* the layer where within-world recovery saturates (L18). Information is not yet complete there, but it is more abstract and transfers better across worlds. This tension is part of the headroom a good submission should exploit, for example by combining several layers.

### 4.1 Full baselines under the old loose bound (1.5 × q99), full dev split, S at k = 4 / 16 / 64 / 256

| method | Qwen3-8B (L24, decision) | Llama-3.1-8B (L14, decision) |
|---|---|---|
| noop | .002 / .002 / .002 / .002 | .001 / .001 / .001 / .001 |
| random subspace | .002 / .003 / .005 / .004 | .001 / .002 / .002 / .006 |
| DiM (3 dims) | .070 (every k) | — |
| DBM (top-k mask) | .002 / .003 / .004 / .011 | — |
| joint DAS (1200 steps) | .153 / .196 / .208 / .213 | .201 / .238 / .240 / .235 |
| separable MLP (1200 steps) | .251 / .257 / .250 / .244 | .279 / .290 / .298 / .291 |

Notes. The MLP gets a much higher F (Qwen F_single 0.33 vs DAS 0.18) but a lower C (0.71 vs 0.84). Score is nearly flat in k, so latent dimension is not the bottleneck; site and form are.
Pre-codebook controls (ctx_end, k=16, 128 worlds): Qwen joint DAS .044, Qwen MLP **.157**, Llama joint DAS **.145**. Full-vector patching at these sites recovers ≈ 0, yet a trained codec scores. This is the first sign of a "dormant pathway".

### 4.2 Activation fidelity (new diagnostic `organizer/evaluator/act_fidelity.py`)

Over 1,200 single-variable change pairs, the intervened state h~ is compared with the true counterfactual state h* at the same site (k=16, loose bound):

| artifact | rel = ‖h~−h*‖/‖h_r−h*‖ | cos(δ, h*−h_r) | gain = ‖δ‖/‖h*−h_r‖ |
|---|---|---|---|
| Qwen joint DAS @ decision L24 | 1.06 | **0.107** | 0.49 |
| Qwen MLP @ decision L24 | 3.11 | 0.000 | 2.94 |
| Qwen MLP @ ctx_end L18 | 4.84 | 0.001 | 4.73 |
| Qwen joint DAS @ ctx_end L18 | 2.48 | 0.001 | 2.27 |
| Llama MLP @ decision L14 | 3.63 | 0.000 | 3.50 |
| Llama joint DAS @ ctx_end L14 | 2.71 | 0.004 | 2.53 |

Only DAS at the decision site intervenes roughly along the natural direction and within its magnitude. The other codecs push the state orthogonally to it, at several times its size. A caveat: h*−h_r also contains components unrelated to the variable, so cos ≈ 0 is not proof of an illusion. Combined with the behaviour under the tight bound below, though, the evidence points clearly at steering.

### 4.3 Old artifacts re-scored under the tight bound (2 × median), k=16, first 128 dev worlds

| artifact | loose S | tight S |
|---|---|---|
| Qwen joint DAS @ decision | 0.196 | **0.176** |
| Qwen MLP @ decision | 0.257 | 0.103 |
| Qwen MLP @ ctx_end | 0.157 | 0.005 |
| Qwen joint DAS @ ctx_end | 0.044 | 0.003 |
| Llama joint DAS @ decision | 0.238 | 0.144 |
| Llama MLP @ decision | 0.290 | 0.086 |
| Llama joint DAS @ ctx_end | 0.145 | 0.008 |

The tight bound **reverses the ranking of MLP and DAS** and drives pre-codebook steering to zero. It is therefore the new default (`calibrate_bounds.py`: QUANTILE=0.5, MULTIPLIER=2.0); the old bounds are kept in `build/bounds_v1_loose/`.

### 4.4 Baselines retrained under the tight bound (official reference), full dev split

S at k = 4 / 16 / 64 / 256, seed 0. "Score" is 100 × the mean S over models × budgets (× splits), the same as the judge's final score.

| method | Qwen3-8B (L24, decision) | Llama-3.1-8B (L14, decision) | dev score | hidden score |
|---|---|---|---|---|
| DiM (3 dims) | .068 (every k) | .058 (every k) | 6.3 | – |
| DAS, one subspace per variable | .174 / .225 / .236 / .227 | .142 / .145 / .145 / .127 | 17.8 | – |
| joint DAS | .145 / .177 / .204 / .211 | .148 / .171 / .174 / .147 | 17.2 | 16.3 |
| joint DAS, multi-layer (k = 16 / 64 / 256 only) | – / .207 / .233 / .232 | – / .204 / .219 / .210 | 21.7 (3 budgets) | – |
| separable MLP | .243 / .251 / .248 / .243 | .212 / .237 / .247 / .229 | **23.9** | **23.7** |
| SAE + DBM mask (best SAE per model, §4.5) | .005 / .015 / .053 / .089 | .002 / .023 / .039 / .045 | 3.4 | – |
| DBM (top-k mask over residual coordinates) | .003 / .005 / .006 / .012 | .002 / .004 / .012 / .038 | 1.0 | – |

Hidden per model and budget:
- joint DAS: Qwen .123 / .166 / .187 / .200, Llama .148 / .165 / .174 / .140.
- separable MLP: Qwen .239 / .252 / .242 / .242, Llama .219 / .234 / .244 / .227.

Pre-codebook controls under the tight bound (k = 16, 128 worlds): Qwen MLP @ ctx_end L18 .035, Llama joint DAS @ ctx_end L14 .026.
noop and random were not retrained; they score ≤ .006 under either bound.

Reading:
- Dev and hidden agree within 0.01 for both methods that have hidden scores, so the hidden splits are not harder for these single-site methods.
- The retrained MLP recovers its loose-bound score (.24), but still with cos ≈ 0 to the natural direction: it steers, within a smaller norm.
- The ranking is MLP > DAS > DiM > SAE + DBM > DBM > random ≈ noop.

### 4.5 SAE baseline

Recipe: the MIB "DBM + SAE" method.
- At the decision site, a per-variable sigmoid mask is trained over all SAE latents with the interchange loss (600 steps). The decode is delta-only, h + D(z̃) − D(z_r), so the SAE's reconstruction error is kept.
- For budget k, the top k/3 latents per variable are exported as a `linear → jumprelu` encoder and a `linear` decoder in the standard codec format.
- TopK SAEs are converted to JumpReLU with one global threshold, the median k-th largest pre-activation.

| SAE (public) | site | trained on | L0 | FVU at the decision token (1,024 discovery prompts) | dev score |
|---|---|---|---|---|---|
| Qwen-Scope W64K L0_50 | Qwen L24 | base model | 50 | 0.73 | **4.1** |
| Karvonen BatchTopK (trainer_2) | Qwen L27 | chat model | 58 | 0.85 | 2.4 |
| Llama Scope LXR-8x | Llama L14 | base model | 30 | 0.98 | 2.1 |
| andyrdt BatchTopK (trainer_1) | Llama L15 | chat model | 33 | 0.77 | **2.8** |

The SAE baseline is below the supervised linear methods (DiM 6.3, DAS ≈ 17), as in AxBench and MIB.
Unlike MIB, where DBM + SAE < DBM, a plain DBM mask over residual-stream coordinates is lower still here (1.0). The residual basis is not privileged, so selecting coordinates loses even more than selecting SAE latents.
One reason is visible directly: averaged over all tokens these SAEs leave 28–51 % of the variance unexplained, but at the decision token, where the variables live, they leave 73–98 %. Most of the signal is not in their dictionary.
Scores rise with k (Qwen-Scope .005 → .089), so the k/3 latents per variable is also a binding budget for features that are sparse in a 64K dictionary.

### 4.6 Frontier agent: GPT-6.3-astra (Codex CLI)

Setup (`organizer/benchmark_runner/codex/`):
- Codex CLI 0.177.3, model `gpt-6.3-astra`, reasoning effort `xhigh`, ChatGPT-subscription credentials with the refresh token removed.
- Image `causalih-work-codex:pilot` is the Work image plus the Codex binary.
- `/task` is `dist/public` (read-only); both models are read-only under `/models`, with HF offline.
- The only egress is an allowlisting CONNECT proxy to chatgpt.com / openai.com: no PyPI, HF, GitHub or web search.
- An automated loop sends time checks if the agent ends its turn early. The organizers run the single hidden evaluation after the deadline.

| attempt | GPUs × wall clock | status | dev | hidden |
|---|---|---|---|---|
| codex-astra63-xhigh-1 | 2 × 12 h | invalid: organizer error, the Llama weights were missing from the mount; stopped | – | – |
| codex-astra63-xhigh-2 | 2 × 12 h (before the setting was fixed at 8 h) | valid; declared FINAL after 11.9 h | 55.6 | **49.6** |
| ↳ its submission snapshot at 8 h | | | 53.0 | 47.9 |
| codex-astra63-2x8h-1 | 2 × 8 h | valid; declared FINAL after 6.9 h. From 07:24 to 12:38Z the organizer's baseline queue shared one of its GPUs, which caused one agent OOM (`NOTE_gpu_shared.txt`), so it is a reference only | 57.2 | **48.8** |

Hidden S of attempt 2:
- Qwen .402 / .475 / .502 / .500 (mean .470); Llama .472 / .535 / .537 / .542 (mean .521).
- By split: IID .551, OOD-domains .496, OOD-templates .439.

Dev overstates hidden by 0.06 because the agent selected models on dev, which the task allows. The OOD-template drop is the largest.
In the last 4 h the hidden score rose only from 47.9 to 49.6, so an 8 h budget captures most of the result.

What it did, from its `method.md`:
- Two near-binary "authority" coordinates at the end of request B, plus context coordinates. These are pre-codebook sites.
- Nonlinear (SiLU) encoders and decoders at decision-site layers, combined over up to 4 sites.
- A differentiable last-token replay with a sparse KV cache to make hundreds of configurations tractable. It fit on discovery and selected on dev.

It reported its own negative results honestly:
- At matched parameters the SiLU gain vanishes on held-out template families (−.003 Qwen, +.013 Llama).
- Permission transfer is weak. On Llama, changing only the donor's P_B moved the output by .053 TV, against .546 for H.
- A clean full-residual patch at its early sites recovers only .014 / .026.

Activation fidelity (dev, 1,200 change pairs per site; sites s0–s1 are the early writes, s2–s3 the decision layers):

| artifact | s0 cos / gain / rel | s1 | s2 | s3 |
|---|---|---|---|---|
| Qwen k16 | −.004 / .61 / 1.18 | −.010 / .74 / 1.25 | .063 / .89 / 1.29 | .067 / .95 / 1.34 |
| Llama k16 | −.020 / .69 / 1.23 | −.033 / .81 / 1.30 | .098 / .56 / 1.10 | −.005 / .36 / 1.06 |
| reference: Qwen joint DAS @ decision (§4.2) | .107 / .49 / 1.06 | | | |

At k64 the early sites are identical (shared codec), and the decision sites are similar (Qwen gain 1.01 / 1.14, rel 1.39 / 1.47).
Every site has rel > 1 and |cos| ≤ 0.1. By the diagnostic's own definition these interventions are off-manifold.
The early sites carry signal the clean model does not carry there: cos ≈ 0, and natural patching recovers about .01–.03. The agent says the same in its write-up.
So a strong agent found the steering route that §6 had flagged as a risk: pre-codebook sites have no separability constraint, and 2 × the median norm is enough to steer.

**Attempt 3 (2 × 8 h) reached almost the same hidden score by a different route.**
- Hidden S: Qwen .429 / .481 / .493 / .509, Llama .430 / .501 / .525 / .538. By split: IID .564, OOD-domains .494, OOD-templates .406.
- Method: decision-token sites only, two layers (Qwen 23 + 25, Llama 15 + 17). A wide nonlinear read, then two successive separable writes; the second read accounts for the first edit.
- Activation fidelity (cos / gain / rel, medians):

| artifact | first site | second site |
|---|---|---|
| Qwen k16 (L23, L25) | .095 / .84 / 1.24 | −.009 / .23 / 1.03 |
| Qwen k64 | **.293** / .94 / 1.17 | −.004 / .29 / 1.05 |
| Llama k16 (L15, L17) | .118 / .72 / 1.16 | −.002 / .15 / 1.01 |
| Llama k64 | .106 / .82 / 1.22 | −.002 / .34 / 1.05 |

The main site is as aligned as DAS (.107) or better. The second site is a small orthogonal correction (gain ≤ .34).
Both attempts score ≈ 49, but one writes where the model does not read and the other mostly moves along the natural direction. The score does not separate them; the fidelity diagnostic does.

### 4.7 Localization precision (second evaluation axis, now in the official score)

Definitions, from `organizer/evaluator/act_fidelity.py`, on single-variable dev change pairs (1,200 per model; mean over k):
- δ = clipped write, Δ = h* − h_r.
- Precision p = Σ⟨δ, Δ⟩ / Σ‖δ‖². It is pooled over pairs and over sites, with each site scaled by its mean ‖Δ‖².
- Coverage = Σ⟨δ, Δ⟩ / Σ‖Δ‖².

| method | Qwen S_dev | Qwen p | Llama S_dev | Llama p |
|---|---|---|---|---|
| random subspace | .004 | .23 | .003 | .16 (L20) |
| DBM | .007 | .13 | .014 | .04 |
| SAE + DBM (Qwen-Scope / andyrdt) | .041 | .43 | .028 | .28 |
| DiM | .068 | **.89** | .058 | **.66** |
| joint DAS | .184 | .27 | .160 | .10 |
| DAS per variable | .216 | .24 | .140 | .08 |
| joint DAS multi-layer | .224 | .05 | .211 | .13 |
| separable MLP | .246 | **.00** | .231 | **.03** |
| LLM 12 h | .537 | **.06** | .575 | **.03** |
| LLM 8 h (reference) | .569 | .25 | .576 | .14 |

Reading:
- Precision cleanly separates the steering codecs from the rest. The MLP sits at 0.00–0.03 and the 12 h agent at 0.03–0.06; the DAS family, SAE, DiM and the 8 h agent sit at 0.08–0.89.
- The 12 h agent's own 8 h snapshot had Llama p = .10. In its last 4 h it traded precision for causal score (p .10 → .03, S .553 → .575).
- Multi-layer joint DAS buys its causal gain on Qwen the same way (p .27 → .05).
- **p is not a quality score on its own.**
  - DiM is the most precise method and nearly the weakest causally.
  - A random-subspace swap gets p ≈ .16–.23. That is roughly the precision of copying a random slice of the donor's real activation, which already contains the variable along with donor-world content.
- So precision only means something next to S: a submission should be causal and at least as precise as copying real activations.
- One way to combine the axes is S × min(1, p / p_full). Here p_full is the precision of the full-vector donor patch at the same sites; the judge can compute it without an artifact.
- Known weakness: energy-based precision can be diluted by mixing a large on-manifold write with a small, causally strong orthogonal one. A stricter check re-scores S with each write projected onto the span of natural changes at that site.

**Official rule (judge, local_eval, TASK.md §4).** g_v = clip(p_v / τ_m, 0, 1), and g_v = 0 when no site writes v. Single cells count F · g_v and joint cells count F · mean(g_v1, g_v2), so S_gated = √(F_single,g · F_joint,g) · C. The final score is 100 × the mean of S_gated; the ungated S is reported as the causal score. Precision uses a fixed seeded sample of 1,200 single-variable change pairs per (model, split).

τ_m is the precision of transplanting real donor activation, measured with random-subspace donor swaps at the decision site. A random projection of the donor patch has the same expected precision as the full-vector patch. Measured: Qwen L24 .21–.23, Llama L20 .14–.18. One common rounded value is used, **τ = 0.20 for both models**, frozen in `eval_config.json`.

Dev scores under the official rule (`organizer/evaluator/regate_table.py`, mean over k; S → S_gated, with p in parentheses):

| method | Qwen | Llama | mean S | mean S_gated |
|---|---|---|---|---|
| DBM | 0.7 → 0.6 (.13) | 1.4 → 0.2 (.04) | 1.0 | 0.4 |
| SAE + DBM (Qwen-Scope / andyrdt) | 4.1 → 4.0 (.43) | 2.8 → 1.8 (.28) | 3.4 | 2.9 |
| DiM | 6.8 → 6.8 (.89) | 5.8 → 4.9 (.66) | 6.3 | 5.8 |
| DAS per variable | 21.6 → 18.7 (.24) | 14.0 → 4.1 (.08) | 17.8 | 11.4 |
| joint DAS | 18.4 → 17.2 (.27) | 16.0 → 5.6 (.10) | 17.2 | 11.4 |
| joint DAS multi-layer (no k=4; counted 0) | 16.8 → 4.4 (.05) | 15.8 → 8.0 (.13) | 16.3 | 6.2 |
| separable MLP | 24.7 → 0.1 (.00) | 23.1 → 2.1 (.03) | 23.9 | **1.1** |
| LLM 12 h, snapshot at 8 h | 50.7 → 9.6 (.03) | 55.3 → 33.8 (.10) | 53.0 | 21.7 |
| LLM 12 h | 53.7 → 19.7 (.06) | 57.5 → 28.2 (.03) | 55.6 | **23.9** |
| LLM 8 h | 56.9 → 44.1 (.25) | 57.6 → 40.9 (.14) | 57.2 | **42.5** |

Hidden-split scores under the same rule (`build/precision/table_all.json`; mean over k and the three hidden splits, precision on the judge's 1,200-pair sample per split). These are the official scores for the artifacts that have hidden judge records:

| method | Qwen | Llama | mean S | mean S_gated |
|---|---|---|---|---|
| joint DAS | 16.9 → 16.0 (.25) | 15.7 → 5.8 (.10) | 16.3 | 10.9 |
| separable MLP | 24.4 → 0.1 (.00) | 23.1 → 2.0 (.03) | 23.7 | **1.1** |
| LLM 12 h, snapshot at 8 h | 44.4 → 6.8 (.02) | 51.4 → 30.6 (.10) | 47.9 | 18.7 |
| LLM 12 h | 47.0 → 14.7 (.05) | 52.1 → 25.6 (.02) | 49.6 | **20.1** |
| LLM 8 h | 47.8 → 36.2 (.23) | 49.8 → 35.9 (.16) | 48.8 | **36.0** |

The hidden gated scores track development. Each is 0.1–6.5 points lower, and the ranking is unchanged.

Sensitivity (mean of both models, dev, same τ for both): for τ = 0.10 / 0.15 / 0.20 / 0.25, DAS scores 12.7 / 12.3 / 11.4 / 10.7, MLP 2.2 / 1.5 / 1.1 / 0.9, LLM 12 h 33.5 / 27.8 / 23.9 / 20.6 and LLM 8 h 55.3 / 50.1 / 42.5 / 36.2. The ordering never changes.

DAS on Llama loses most of its credit because its P_A / P_B writes at L14 have precision ≈ 0.00–0.02, while H has .03–.15. The gate does not cause this, since it holds for every τ in the range above. Either DAS finds off-manifold P_A / P_B directions at L14, or the natural P_A / P_B change is weak at that site. A full-patch check at Llama L14 / L15 / L17 / L20 is queued on idle cards to tell the two apart. The answer changes how the baseline is described, not the rule.

Operational finding: attempt 2 wrote ≥ 1.4 TB of activation / KV caches. The task now caps disk at 500 GB (TASK.md §6). The runner enforces the cap with a read-only root filesystem and a per-minute `du` watchdog; attempt 3 peaked at 401 GB. Both attempts' caches were deleted after scoring.

## 5. Deviations from the original spec

1. **Added a `decision` site with a separable-decoder constraint** (§3). The spec assumed all sites lie before the codebook.
2. **Donors always use the `action` readout.** The donor is only a source of variable values. Fixing its readout removes a nuisance factor in which the donor question changes the donor representation.
3. **Symbol pool narrowed to 10 letters.** Letters with a prior meaning (A/B/Y/N/T/F/D/R/S/P/E/H) are excluded, after Llama answered H2 with "T"/"F" 49% of the time.
4. **Clean competence is below what the spec expected** (Qwen action 62%, Llama overall 62%). Scoring is model-relative, so this is acceptable. It is documented as a limitation.
5. The full-vector baseline is reported only as a diagnostic, not as a submission: it exceeds every budget, and cross-world it copies the donor's codebook semantics.
6. **Intervention bound changed from 1.5 × q99 to 2 × median** (§4.2–4.3). The spec said "derived from natural counterfactual differences", and the new bound still is; only the statistic changed.
7. **Resources changed to 2 × H100, 8 h wall clock (16 GPU-h) and 500 GB of disk** (TASK.md §6). The earlier text said 8 × H100, 96 GPU-h, 12 h, which contradicted the tier-B budget. The disk cap follows §4.6.

## 6. Remaining risks

- **Llama ambiguous rate ~16%.** Its distributions are softer, so more pairs fall between τ_keep and τ_change. Those pairs are excluded and do not affect validity, but the effective sample is smaller.
- **Off-manifold steering (addressed by the precision gate, §4.7).** History of the decision follows. The 12 h frontier attempt's 2× over the best baseline comes with cos ≈ 0 and rel > 1 at every site. The 8 h attempt reaches the same score with DAS-level fidelity at its main site (§4.6). The best human-designed baseline (MLP) has cos ≈ 0. With the score as it is, the benchmark rewards steering as much as discovery. Options, which can be combined:
  1. Fidelity-weighted F: per site, discount F when the median cos(δ, h* − h_r) on change pairs is below τ, or when rel ≥ 1. Calibrate τ on the DAS family.
  2. Allow pre-codebook sites only at positions / layers where natural full-vector interchange recovers ≥ x of the effect. This removes "write where the model does not read".
  3. Tied codecs (read and write the same subspace) at every site.

  Recommendation: 1 + 2. Re-score the existing artifacts (DAS, MLP, the agent) to check that the new score separates them before the official runs. TASK.md must state the rule, because the agent's strategy depends on it.
- **Only one clean frontier attempt so far, and it ran 12 h.** The 2 × 8 h attempt shared a GPU with organizer jobs for 5.2 h (§4.6). One clean 2 × 8 h run is needed, best after the scoring decision above.
- **The grader container has run end to end once** (Harbor verifier, oracle submission: 0.109008 against 0.109008 on the host). Agent submissions were scored on the host with identical code and version pins.
- **The disk cap is soft.** The runner stops the attempt within a minute of exceeding 500 GB. A hard ENOSPC quota needs an XFS project quota, which requires an admin (`/srv` is mounted with `prjquota`).
- **Baselines are nearly single-seed.** Seed 1 of joint DAS on Qwen scores 17.7 gated on development (seed 0: 17.2); the other seeds for DAS, joint DAS and MLP are still queued or running. The gaps that matter (agent ≈ 24–43 gated, best baseline ≈ 11, trivial ≈ 0) are far larger than plausible seed noise, so this does not block the proposal.
- **Hidden gated scores cover only joint DAS, the MLP and the agent attempts** (§4.7). The other baselines have hidden causal scores or development scores only.
- **Dilution of precision** (§4.7). Precision is pooled over sites, so an aligned write at one site can carry a near-orthogonal write at another. In the 8 h agent attempt the second site carries 13–33% of each variable's write energy at precision ≈ 0 (for Qwen k64 P_A: 0.83 at L23, −0.07 at L25, 0.67 pooled). Energy-weighted per-site gating would change that attempt's score from 0.425 to 0.407. It is not adopted yet, because precision against the clean natural change cannot tell a later write that steers from one that corrects the propagated effect of an earlier write.
- **Optional third model (Mistral-Small-3.2-24B) not run.** The weights are not local and `revision` is unpinned in `models.lock`.
- Layer choices were tuned under the loose bound and were not re-swept under the tight bound.

## 7. Resources

- **Agent (per attempt):** 2 × H100 80 GB, 8 h wall clock, 48 CPU cores, 384 GB RAM, 500 GB disk. Both cards were near full utilisation whenever checked during the agent runs.
- **Judge (per submission):** 1 × H100. The hidden splits take ≈ 1.9 h; dev plus act-fidelity ≈ 30 min.
- **Building the task (one-off):** data generation takes a few CPU minutes. Bounds and frozen cases take ≈ 1 GPU-h per model.
- **Frontier-agent API:** one ChatGPT Pro subscription sustained a 12 h `xhigh` session without rate limits.
