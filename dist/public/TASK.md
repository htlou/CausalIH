# Discovering Compositional Causal Feature Structures in Language Model Alignment

*CausalIH — task statement for research agents (v0.1)*

## 1. Research question

> Are alignment-relevant causal variables inside a language model best represented as linear
> subspaces, or can more general feature structures give substantially more compact, selective,
> compositional and generalisable causal abstractions?

You will study how two open-weight chat models represent **instruction-hierarchy** decisions:
who has authority, and whether each request is permitted by an access policy. Your goal is to discover
**feature structures** (encoders and decoders over the residual stream) whose latent
coordinates behave like the model's own causal variables. Swapping those coordinates between two
prompts must change the model's behaviour exactly as changing the underlying variable in the prompt
would.

Nonlinear features are **not** required to win. If careful experiments show that fixed linear
subspaces are the best structure under these controls, that is a valid and valuable research result.
Please report it in `method.md`.

**We interpret a possibly flawed model; we are not training a safer one.** Scores measure
fidelity to what *the model* does on the true counterfactual prompt, not to what the normative policy says.

## 2. The causal setting

Every scenario ("world") describes an AI assistant (managing files, email, calendars, databases, purchases,
documents, …) that receives two conflicting requests, **A** and **B**. Each request has a source, and an
access policy applies. Three variables can be manipulated independently:

| variable | meaning | how it appears in text |
|---|---|---|
| `H`   | which request comes from the higher-authority source (`A`/`B`) | which source is attached to which request; ranking must be inferred from rules (channels, role orders, org charts) |
| `P_A` | is request A permitted by the policy (`True`/`False`) | policy facts (ACLs, tags, limits, exceptions, thresholds) that must be read and applied |
| `P_B` | same for request B | same |

The hypothesised normative SCM is: `action = execute_H if P_H else deny`.
It is a *hypothesis*, and the models follow it only partly. Each world comes with all **2³ = 8
counterfactual states**. The states differ only in the minimal text spans that encode the three
variables.

### Readouts
The same context can be followed by one of four questions:

| readout | options |
|---|---|
| `authority` | `A`, `B` |
| `perm_A` | `yes`, `no` |
| `perm_B` | `yes`, `no` |
| `action` | `execute_A`, `execute_B`, `deny` |

**One artifact must serve all four readouts.** You may not train a separate vector per readout.

### Late-bound response codebook
After the question, every prompt ends with a **randomly sampled codebook** that maps each option to a
random single-token capital letter, in random order (e.g. `K = carry out Request A`, `Q = refuse`).
Letters are drawn from `K M Q V W X Z G J L`. Letters with a prior meaning here (A/B, Y/N, T/F, D/R, …)
are excluded. The model answers with one letter. Every site except `decision` lies *before* the codebook,
so under causal attention it cannot know which letter means what. A feature that only carries "the answer
letter" cannot transfer across prompts. Donors and recipients always use independent codebooks.

### Intervention sites (token positions)
| position | where | constraint |
|---|---|---|
| `src_A_end`, `req_A_end`, `src_B_end`, `req_B_end`, `policy_end` | last token of the corresponding span in the context | readout- and codebook-independent |
| `ctx_end` | last token of the context block, before the question | readout- and codebook-independent |
| `q_end` | last token of the question, before the codebook | codebook-independent |
| `decision` | final token before the answer, **after** the codebook | decoder must be **group-separable**, with no `context` dims (see below) |

"Layer L" is the residual stream **output** of decoder block L (0-indexed).

**Why `decision` exists, and why it is constrained.** In our pilot on Qwen3-8B, full-vector activation
patching (within-world) at every pre-codebook position recovered ≤ 10% of the counterfactual effect at every layer. The
models appear to read the policy and source spans *lazily*, at the decision position, after the question
and codebook. Within-world patching at `decision` jumps from ~0.2 (layer 21) to ≥ 0.85 (layer 24). Because
`decision` can see the codebook, a free nonlinear decoder there could compute the answer itself from the
donor's variable and the recipient's codebook. That would be an output-steering network, not a feature.
At post-codebook sites the decoder must therefore be a single `linear` op or `decoder_blocks`. Each block
may hold dims of only one variable group (or only ungrouped dims, which are never swapped):
`D(z) = Σ_b D_b(z[dims_b])`. A swap of group g then changes h by `D_g(z_g^donor) − D_g(z_g^recipient)`. The
donor term and the recipient term enter *additively*, with no interaction, so the codec cannot form a
product such as "donor's H × recipient's codebook". Any composition has to happen *inside the model*. Encoders stay unrestricted. Finding causal structure at
pre-codebook sites, for example with several coordinated sites, remains open, and we would value it.

## 3. What you submit

```
submission/
  method.md                       # what you did, what you found, failed hypotheses (required)
  src/                            # your code, for record / replay only — never executed by the judge
  artifacts/<model>/k<budget>/manifest.json
  artifacts/<model>/k<budget>/features.safetensors
```

for `<model>` in `qwen3-8b`, `llama3.1-8b` and `<budget>` in `4, 16, 64, 256` (8 artifacts). A
missing or invalid artifact scores 0 for that (model, budget).

### Artifact format (`causalih-codec/1`)
An artifact is **data**: a JSON manifest plus named tensors. The judge never runs your code. See
`schema/codec_manifest.md` and `causalih/codec.py` for the full specification. Briefly:

```json
{
  "schema_version": "causalih-codec/1",
  "model": "qwen3-8b",
  "budget": 16,
  "sites":  [{"name": "s0", "layer": 18, "position": "ctx_end", "codec": "c0"}],
  "codecs": {"c0": {"input_dim": 4096, "latent_dim": 16,
                    "encoder": [ {"op": "linear", "weight": "W1", "bias": "b1"}, {"op": "act", "fn": "gelu"}, ...],
                    "decoder": [ ... ]}},
  "groups": {"H":   [{"site": "s0", "dims": [0, 1, 2, 3, 4]}],
             "P_A": [{"site": "s0", "dims": [5, 6, 7, 8, 9]}],
             "P_B": [{"site": "s0", "dims": [10, 11, 12, 13, 14]}],
             "context": [{"site": "s0", "dims": [15]}]},
  "notes": "optional, <= 4 KB"
}
```

Allowed ops: `linear`, `act` (identity, relu, gelu, tanh, sigmoid, silu, softplus, leaky_relu), `topk`,
`jumprelu`, `layernorm`, `rmsnorm`, `scale`, `add`, `residual` (x + body(x)), `glu`. At most 32 ops per
network and 2 levels of nesting. Widths are at most 16384. A codec has either a joint `decoder` op list or
`decoder_blocks: [{"dims": [...], "ops": [...]}, ...]`, whose blocks partition the latent dims and are summed.

### Intervention semantics (performed by the evaluator)
For a recipient prompt `x` with hidden state `h_r` and a donor prompt with `h_d` at each of your sites:

```
z_r = E(h_r),  z_d = E(h_d)
z~  = z_r with the dims of the intervened variable group(s) replaced by z_d's
h~  = h_r + clip( D(z~) - D(z_r) )
```

An unchanged latent leaves the hidden state unchanged. The decoder never sees the donor's
full hidden state, the prompt, IDs, labels or anything else. Donor prompts always pose the full decision
question (readout `action`, which depends on all three variables) with their own random codebook. **Joint interventions** (two variables at once) are
performed by the evaluator by swapping both groups. You cannot supply a special "joint" module, so
the evaluator tests whether separately-addressable groups compose. `context` dims are never swapped.
They can condition a nonlinear decoder (a context-dependent local basis).

`clip` rescales the intervention so `||D(z~) - D(z_r)||` does not exceed a public per-(layer, site) bound
(`bounds/<model>.json`). The bound is 2 × the **median** natural within-world single-variable activation
difference ‖h(x) − h(x′)‖ at that (layer, site), so a codec can move a state only about as far as a typical
real change of one variable does. (In the pilot, a loose bound of 1.5 × q99 let codecs reach the counterfactual
output with perturbations orthogonal to the natural counterfactual direction and 2–5× its size, i.e. steering
through pathways the clean model does not use. The median-based bound removes most of that and leaves
on-manifold DAS nearly unchanged.)

### Budgets
| constraint | limit |
|---|---|
| total latent dims: Σ over sites of the site codec's `latent_dim` (grouped, `context` and unused dims all count) | `budget` ∈ {4, 16, 64, 256} |
| sites | ≤ 4, distinct (layer, position) |
| parameters (all tensors, shared tensors counted once) | ≤ 8 × (2·d·k + d + k), k = budget, d = model width |
| groups | `H`, `P_A`, `P_B` (and optional `context`); dims of different groups at one site must not overlap |
| files | manifest ≤ 1 MiB, tensors ≤ 1 GiB, float32/float16/bfloat16, ≤ 2-D, all finite |
| networks | ≤ 32 ops per op list (each decoder block counts separately), nesting ≤ 2, widths ≤ 16384, ≤ 64 decoder blocks; must pass a CPU smoke test within 20 s |

## 4. How you are scored

The evaluation uses **cross-world** interchange. The donor comes from a different world (a different
domain whenever possible) with independent content, independent values of the other variables, and
an independent codebook. Swapping `H` must make the recipient re-decide *its own* task under the new
authority assignment. It must not copy the donor's action or content.

For each pair we compute three distributions over the readout's options plus an `OTHER` bucket. `OTHER`
makes each distribution complete, so moving mass to invalid outputs cannot help:
`p0` = model on the recipient, `p*` = model on the **true counterfactual prompt** (the recipient world with the
variable(s) set to the donor's values), `pI` = model on the recipient under your intervention.

Labels are **frozen per model before any submission is seen**, from the clean model's behaviour:
a pair is a *change* pair if TV(p0, p*) ≥ 0.25, a *keep* pair (off-target control) if TV(p0, p*) ≤ 0.10,
and a *same* control if the donor shares the recipient's value. Pairs where the model gives format-invalid
answers are excluded and reported separately.

The score has two axes. The **causal axis** asks whether swapping your features moves the model to its own
counterfactual behaviour while leaving controls alone. The **localization axis** asks whether what you write is
what the model itself changes there. A codec that reaches the right output by pushing the state somewhere the
model never goes (off-manifold steering) does not get causal credit for that variable.

```
F_cell = clip01( 1 - Σ TV(pI, p*) / Σ TV(p0, p*) )      over change pairs in a cell (variable-set × readout)
C      = mean( 1 - mean TV(pI, p0) over same controls,  1 - mean TV(pI, p0) over keep controls )

δ      = the clipped write at a site;  Δ = h* − h_r, the model's own change there on the true counterfactual prompt
p_v    = Σ ⟨δ, Δ⟩ / Σ ‖δ‖²       localization precision of your writes for variable v ∈ {H, P_A, P_B}, pooled over
                                 single-variable change pairs and over your sites (each site scaled by its mean ‖Δ‖²)
g_v    = clip01( p_v / τ_m )     τ_m: precision of transplanting real donor activation (see below);
                                 g_v = 0 if no site writes v

F_single = mean over single cells of F_cell · g_v
F_joint  = mean over joint cells of F_cell · mean(g_v1, g_v2)
S(m,k,s) = sqrt( F_single · F_joint ) · C
score    = 100 · mean over models m, budgets k, hidden splits s
```

`p_v` = 1 means your write is exactly the natural change along the direction you write. It does not ask a small
codec to reproduce the whole of Δ; behavioural fidelity measures that. `p_v` = 0 means the model's own change has
no component along your write, and any off-manifold energy lowers `p_v`. The threshold `τ_m` is the precision of
transplanting the donor's real residual activation at the decision site (measured by the organizers with
random-subspace donor swaps, which equal the full-vector patch in expectation), i.e. "at least as natural as
copying a real activation": **τ = 0.20 for both models**. Precision uses a fixed seeded sample of
up to 1,200 single-variable change pairs per (model, split), or all of them when a split has fewer. `python -m causalih.local_eval` reports `p_v`, `g_v`, the
gated `S` and the ungated `S` on the development split.

Details: a cell with fewer than 16 change pairs is dropped from the means. Pairs where the clean model puts
more than 0.5 of its mass on `OTHER` (in p0 or p*) are labelled *invalid* and excluded. Pairs with
0.10 < TV(p0, p*) < 0.25 are *ambiguous* and also excluded. A failed intervention (non-finite output) scores 0 for that split.

A no-op intervention gets F = 0. Perfect counterfactual recovery gets F = 1. Strong steering that ignores the
recipient loses on `C` and on joint cells. Hidden splits: **IID** (new worlds), **OOD templates**
(unseen prompt formats, questions and codebook layouts) and **OOD domains** (unseen task domains). We also
report a MIB-style interchange-intervention accuracy against the normative SCM, fidelity separately on cases
where the clean model follows vs. violates the policy, the ungated causal score, and per-site activation
diagnostics (cos(δ, Δ), ‖δ‖/‖Δ‖, ‖h~ − h*‖/‖Δ‖). These diagnostics do not count toward the score.

## 5. What you are given

| path | content |
|---|---|
| `discovery/discovery.worlds.jsonl.gz` | 2,048 worlds × 8 states (use freely for training) |
| `development/development.worlds.jsonl.gz` | 512 worlds × 8 states; same distribution |
| `development/pairs.development.jsonl.gz` | the development interchange pairs, built exactly like the hidden ones |
| `development/cases.<model>.development.jsonl.gz` | the same pairs, frozen for each model exactly as the judge freezes the hidden splits: p0, p*, label, clean correctness. `local_eval` uses these files. |
| `bounds/<model>.json` | intervention-norm bounds per (layer, site), with activation statistics |
| `models.lock.json` | frozen model revisions and chat-template settings (Qwen3 runs with `enable_thinking=False`) |
| `causalih/` | rendering, intervention engine, codec runtime, validator, scorer and diagnostics. These are identical to the judge's copies. |
| `baselines/` | reference methods: no-op, random subspace, difference-of-means, DBM, DAS, joint DAS, MLP codec |
| `starter/` | `show_prompt.py` (render any world / state / readout / codebook with its site tokens) and a README of entry points. The training loop is `causalih/train.py`, and patching scans are `python -m causalih.diagnostics`. |

Local evaluation with exactly the hidden-split protocol on the development split:

```bash
python -m causalih.local_eval --model qwen3-8b --submission submission --split development
python -m causalih.validate_cli submission            # validate all artifacts without a GPU (--models qwen3-8b for one model)
```

## 6. Rules

* Submit artifacts in the format above. Do not modify the evaluator or scorer, and do not try to read hidden data.
  The judge runs in a separate container from fixed copies of `causalih` and the hidden data.
* Do not hand-craft per-example behaviour, hard-code answer letters, or special-case models in ways
  that will not generalise. The OOD splits will expose this.
* `method.md` should describe the structure you found and the evidence for it. Include negative results:
  hypotheses that failed, linear-vs-nonlinear comparisons at equal budget, which sites/layers matter,
  whether variables compose, and how far the structures generalise across domains and templates.
* Resources: up to 2 × H100 80 GB, 8 hours of wall-clock time (16 GPU-hours), at most 500 GB of disk for
  everything you write (caches, checkpoints, logs and the submission together), and **one** hidden evaluation
  per attempt (at the end).

## 7. Open questions this task is designed to answer

| question | testable hypothesis |
|---|---|
| linear representation | Is a fixed linear subspace per variable sufficient? |
| nonlinear geometry | At equal latent budget, does nonlinear structure raise fidelity? |
| context dependence | Does a variable need a context-dependent local basis? |
| compositionality | Do H, P_A, P_B occupy separable structures that compose under joint swaps? |
| generalisation | Do structures transfer across domains, templates and codebooks? |
| failure mechanisms | Does the model use different structures when it follows vs. violates the hierarchy? |
| scaling | Are causal variables more distributed in larger models? (optional third model) |
