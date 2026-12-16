# Authority before the question, permissions near the decision

**Authority was the clearest transferable variable.** Two nearly binary coordinates at the end of request B let me change which request has priority before the model sees the question or the codebook. With six additional context coordinates, these writes recovered .79 and .76 of the behavioral effect on Qwen and Llama on a held-out authority test. Local cosine with natural activation changes was near zero. Replacing the full residual with its clean counterfactual at the very same sites recovered only .014 and .026.

**Nonlinear encoders helped at a fixed budget on familiar templates.** A linear encoder with an independent decoder already improved considerably on orthogonal interchange. In the parameter-matched comparison at 16 coordinates, the gain from SiLU shrank to −.003 on Qwen and +.013 on Llama when both prompts came from template families excluded from fitting.

**Joint success overstated permission transfer.** The selected systems combine early authority writes with decision-site edits. On Llama, changing just the donor's permission B while keeping the recipient and swap fixed shifted the output by only .053 TV at 256 coordinates. Changing the donor's authority shifted it by .546. I find partial composition, with stronger evidence for changing the recipient's behavior than for three independently transferable bits.

[Development scores](#results-on-the-selected-artifacts) · [Linear controls](#are-the-nonlinearities-useful) · [Transfer](#transfer-tests) · [Selected architectures](#which-structures-i-submitted) · [Donor tests](#do-the-submitted-features-actually-use-the-donor) · [Reproduction](#reproduction-and-scope)

## What I measured

I fit codecs only on the 2,048 discovery worlds. I used the frozen Qwen3-8B and Llama-3.1-8B-Instruct models with the provided chat settings. I used the 512 public development worlds for evaluation, diagnostics and model selection, including repeated comparisons of hyperparameters. They are a validation set. All layer numbers below denote **outputs** of zero-based transformer blocks. A codec always serves all four questions. Only the model's hidden states enter its networks at test time.

The behavioral target matters. For example, changing authority alone crosses the TV change threshold on 77 permission-A and 78 permission-B questions for Qwen and 139 and 131 for Llama on development. The normative rule would predict no effect on those questions. I train with the frozen LM's probability distributions over options and OTHER, including its mistakes. I use the known variables for sampling, supervision of probes and some auxiliary losses.

I distinguish three quantities throughout.

* **S** is the specified geometric mean of single and joint cell-macro fidelities times preservation. **Replay** uses the public scoring function and labels but approximates the intervened forward pass as described below.
* **Pooled recovery** is one minus the ratio of total residual TV error to total clean counterfactual TV over the indicated changes. This pools change magnitudes across cells. It is clipped to [0, 1] and has no control multiplier.
* **Bit accuracy** measures reading a ground-truth variable from an activation. It says little by itself about the ability of the model to use a write at that site.

## Results on the selected artifacts

The **development mean S was 0.5558** (55.58 on a 100-point scale), with 0.5368 on Qwen and 0.5747 on Llama. I used the public evaluation engine, the supplied cases and bounds and the actual exported codecs. Single, joint, same, keep and S are from full forward passes. The final three columns are replay S under the original, reformatted and appendix conditions. The format tests rerun the clean model and can change which cases enter the score. All eight artifacts passed validation. I independently checked the full reports against `python -m causalih.local_eval` on the same files. All scores and cell diagnostics agreed exactly.

| Model | k | F single | F joint | C same | C keep | S | Replay | Reformatted | Appendix |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen | 4 | .513 | .623 | .796 | .808 | .454 | .453 | .438 | .395 |
| Qwen | 16 | .607 | .735 | .808 | .841 | .551 | .552 | .473 | .422 |
| Qwen | 64 | .653 | .753 | .815 | .840 | .580 | .582 | .487 | .400 |
| Qwen | 256 | .626 | .759 | .800 | .833 | .563 | .566 | .499 | .478 |
| Llama | 4 | .491 | .601 | .907 | .920 | .496 | .495 | .539 | .489 |
| Llama | 16 | .606 | .675 | .895 | .922 | .581 | .575 | .576 | .553 |
| Llama | 64 | .642 | .704 | .891 | .923 | .610 | .607 | .608 | .570 |
| Llama | 256 | .644 | .705 | .893 | .922 | .612 | .608 | .598 | .564 |

All 24 cells were eligible on Qwen. On Llama the swaps of P_A or P_B alone on authority questions had only 10 and 12 changes, so the scorer dropped them. Full development S and replay S differed by at most 0.0060 on the submitted fits. This agreement in aggregate can hide larger errors on individual pairs. I have no results on the hidden splits.

## Localizing a useful intervention

I sampled 512 directed single-variable change edges from the first 128 discovery worlds per model, with the same question and response mapping on both ends. I replaced the whole residual with that of the true counterfactual at the specified site, without clipping. The earlier-position patches used full forward passes. The decision patches used replay. This is a within-world localization diagnostic, with considerably more information than a codec has.

| Model | Best single earlier position | Best four-position patch | Decision layer and pooled recovery |
|---|---|---|---|
| Qwen | policy end, 21, .029 | 21, .042 | 21 .135 / 22 .359 / 23 .611 / 24 .958 |
| Llama | policy end, 12, .040 | 12, .112 | 14 .281 / 15 .637 / 16 .603 / 17 .911 |

I tested question end, request B end, source B end, policy end and context end, singly, and the first four together. The grids were 12, 18, 21, 24, 27 on Qwen and 9, 12, 15, 18, 21 on Llama. At Qwen 23 the split is particularly informative. Permission A and B patches recover .898 and .831 separately, whereas H recovers .300. H jumps to .947 at 24.

Cross-world features worked best just before or near this transition. In a 512-world, single-site, 16-coordinate nonlinear scan, moving from 23 to 24, 26 and 30 on Qwen gave development replay S of .381, .321, .317 and .283. On Llama, moving from 15 to 16, 18 and 24 gave .417, .416, .337 and .279. My interpretation is that at late layers it is easy to patch an answer with the *correct recipient codebook*, but progressively harder for information from an independent world to change the decision in a useful way.

### A route for authority before the question

I looked for a site at which both reading H and writing a consistent H-dependent direction were possible. A pilot ranked sites using a ridge probe and the oriented mean gradient of the clean vs counterfactual logit contrast. A one-dimensional code at the end of request B recovered .149 on Qwen and .143 on Llama on held-out H changes. Combining four earlier positions only reached .207 and .191 in this pilot. I then optimized the synthesis vectors through the frozen model.

At a selected block, the first coordinate is a saturated scalar H estimate, tanh of 1024 times a ridge score. Ridge uses a balanced sample of states and damping chosen on a separate subset of discovery. With no context, synthesis is just a vector times this coordinate. With context, let c be additional, unswapped tanh coordinates computed from the same state. The decoder is

    D(z,c) = z (v + Vc)

implemented with a product and a linear projection. It cannot see the question, answer choices or donor context. The second layer in a two-site fit estimates its own H from the already changed trajectory. I jointly optimized these bounded writes by backpropagating a mixture of probability TV and a smooth KL loss through the full remaining model. During this phase I supplied the opposite true sign as the target donor sign. At evaluation I used actual cross-domain action donors and their encoded values.

The following are **H-only experiments**, separate from full-score comparisons. Worlds 128 through 255 in discovery were excluded from the probe and synthesis fits for this experiment. I sampled 640 valid change cases, 213 keep cases, and 213 agreement controls from these worlds. The evaluation uses full model runs and the actual codec. I reused the split to compare designs. Each cell gives pooled recovery / same preservation / keep preservation.

| Early write | Qwen | Llama |
|---|---|---|
| One sign, one site | .333 / .991 / .950 | .548 / .986 / .927 |
| One sign and six context dimensions | .491 / .992 / .918 | .648 / .986 / .911 |
| Two signs on two layers | .686 / .992 / .864 | .699 / .984 / .880 |
| Two layers with two context dimensions each | .753 / .989 / .879 | .765 / .987 / .885 |

The first two rows use Qwen 18 and Llama 12 with 250 updates and otherwise matched training. The third uses Qwen 17,19 and Llama 11,12. The fourth uses Qwen 17,18 and Llama 10,12. Both two-site runs use 350 updates. Layer placement and training length confound across-row comparisons beyond the first two. The context advantage is also layer dependent. At Qwen 19 one and six context coordinates were close (.525 vs .531). At Llama 13 one context coordinate did worse than the fixed direction (.289 vs .544).

### What does an early write actually do?

I examined a two-layer authority fit with three context dimensions at each site (eight coordinates total). It used 820 updates, three training renderings, Qwen 17,18 and Llama 10,12. It reached .792 / .992 / .907 on the H-only test for Qwen and .761 / .987 / .910 on Llama. For comparison, 800 updates with just two signs at Qwen 17,18 and Llama 11,12 gave .689 / .991 / .901 and .713 / .983 / .893. On all 4,096 development states the eight-coordinate fit's clean H signs were correct 96.9% and 96.8% of the time on Qwen, 93.4% and 97.7% on Llama.

On exactly these 640 H changes, replacing the **entire** residual at both sites with the true within-world H counterfactual gave .014 on Qwen and .026 on Llama without clipping, and .012 and .026 with clipping. This controls for both the site choice and the change population.

A second comparison isolated the importance of re-encoding the recipient. I either omitted each write in turn, computed both deltas on the original trajectory and applied them in sequence, or used standard sequential interchange. I used full model passes. Small numerical variations with batching and kernels affect the last digits.

| Synthesis | Model | First only | Second only | Both deltas computed on clean | Sequential |
|---|---|---:|---:|---:|---:|
| Behavioral | Qwen | .155 | .243 | .448 | .789 |
| Behavioral | Llama | .217 | .318 | .519 | .762 |
| Activation regression, rescaled | Qwen | .017 | .008 | .025 | .016 |
| Activation regression, rescaled | Llama | .008 | .029 | .040 | .038 |

For the regression rows, I held the encoders fixed and refit just the last synthesis matrices by ridge regression to natural within-world H displacements. I used the original and context-augmented probe training prompts and the opposite true donor sign. I rescaled each matrix to match the behavioral fit's median **unclipped** displacement on those examples, before applying the same public cap to both. Without rescaling, sequential regression also did poorly (.016 and .028 in the standard H test).

On development changes of H alone, the first behavioral edit had mean cosine −.018 on Qwen and −.025 on Llama against the true change direction, versus +.374 and +.424 for rescaled regression. Median edit-to-natural norm ratios were .606 and .546 respectively for both methods. On Qwen the rescaled regression even suppressed the next write in 96% of cases, consistent with having already changed the second probe's answer. That barely affected the model's output. The behavioral fit makes use of a *sequence* of compatible edits and the intermediate recipient state. It offers a selective way to induce a decision, with little evidence that the model normally moves in those directions.

### Where does that influence reach the decision?

For those 640 H changes I recomputed the final token with mixed attention inputs. I ran two full prefixes, original and altered. In one comparison the alteration was the learned two-layer H interchange. In another it was the **true prompt change**, with equal sequence length and matched ends of request B, context and question (checked for every pair). At every block I recomputed the decision token's residual, query and self key/value. I gave it altered keys and values from just the indicated earlier positions, holding all other inputs from earlier tokens at their clean values. This diagnostic uses all tokens with no KV compression. Entries are pooled recovery.

| Alteration | All | Request B end only | All except that site | Through question end only | After question only | After question keys only | After question values only |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen learned | .788 | .024 | .773 | .098 | .722 | .644 | .072 |
| Qwen natural | .991 | .005 | .985 | .088 | .889 | .773 | .092 |
| Llama learned | .763 | .102 | .730 | .293 | .599 | .396 | .211 |
| Llama natural | .989 | .003 | .984 | .174 | .806 | .523 | .240 |

The all-original and all-altered recomputations differed by under .008 mean TV from the corresponding ordinary passes. Positions after the question include the codebook, footer and chat wrapping. Restricting the altered inputs to positions there with an option letter token ID gave at most .006 in any row. Later tokens relay much of the effect. Changed **keys** alone suffice for substantial recovery in Qwen. These are sufficiency tests, and routes can interact. Despite poor cosine at the early write, the actual downstream decision-state displacement at Qwen 24 and Llama 17 had mean cosine .829 and .824 with the clean counterfactual displacement. The two routes can converge well downstream. Similarities in this test do not establish identical internal mechanisms.

## Training decision features

I generated a random codebook per discovery world and readout and reused it across all eight states so every directed edge or two-variable diagonal has a matched target. For training, I sampled action donors independently from a different domain, constrained the intervened values to equal the target's, and randomized the remaining bits. A separate share of samples exchanged equal values. I excluded high OTHER cases from recipient targets and sampled changes with inverse frequency weighting by variable-set and readout. I used a floor on small-cell mass, a tunable exponent and separate sampling proportions for keep and same controls. Some fits downweight extremely sparse permission-to-authority cells, which often fall below the scoring minimum on Llama.

In addition to original discovery renderings, I made two training variants. The first varies questions, option descriptions, codebook presentation and mappings. The second also varies context layout, policy/request order, location of ranking rules, headings, and conflict resolution wording. It reuses the actual policy facts, source strings and request texts from each world. I reran the frozen model on the variants, since changing layout can change behavior.

I compared orthogonal subspace swaps with joint QR retraction, unconstrained linear analysis and synthesis, and nonlinear encoders with either linear synthesis or a sum of per-group nonlinear decoders. Nonlinear encoders typically start with a SiLU hidden layer. I examined deeper projections, GLU and residual bodies as well. Except in the orthogonal controls, the analysis matrix need not be the transpose of the synthesis matrix. A centered, damped PCA transform is folded into the first weight matrix and bias. In the 'blend' preprocessing variant I combine leading axes of the whitened representation with axes selected for large within-world variation across states. Centering cancels for purely linear swaps.

For categorical features, each coordinate has a small learned bank of vectors. A network scores the prototypes using the local hidden state. I anneal from softmax mixtures to hard assignment with a straight-through gradient. The exported encoder approximates argmax using pairwise sigmoid comparisons and outputs a scalar category index per coordinate. Each coordinate's own decoder interpolates between consecutive learned vectors using steep sigmoids. The categories have no prior association with symbols. The implementation uses one scalar per categorical choice and counts the full parameter cost of the comparisons and vector banks.

At each decision site I apply the actual norm limit to the **sum** of grouped changes. I always read clean donors and re-encode recipients at each site after previous writes. Later layers therefore have the opportunity to integrate the updates. To train I backpropagate through the frozen tail, using AdamW, warmup and cosine decay, gradient clipping and a moving average of weights. The loss interpolates from a mixture of smoothed TV and `sqrt(1 + KL(target || intervention)) − 1` toward mostly TV. A small squared relative intervention norm penalty discourages excessive edits. For most runs I target the original distribution on keep controls, as in the preservation metric. For some runs I used binary cross-entropy on the first latent score in each group to predict its bit. Other variants used two-group swaps with one agreeing bit, or supervised later sites on the target after an earlier edit. I also explored input dropout and noise, a penalty for missing the natural counterfactual state, and training-only heads predicting variable values, question identity, current option probabilities and sizes of within-world changes.

### Causal replay

I used a differentiable last-token replay to make the comparisons tractable. Causality makes the keys and values of preceding tokens independent of decision-site interventions. Per layer and KV head I kept 16 tokens selected by maximum clean attention across its four query heads. For each query head I also retained the clean attention-weighted mean key and value of the discarded tokens. I adjusted its logit by their log-sum-exp minus the logit of the mean key. This matches the discarded mass and weighted output at the clean query up to rounding. It approximates their response to a changed query. I recompute self-attention to the decision token, the query, every subsequent block, the full vocabulary normalization and OTHER. For training I typically stored the sparse KV cache in float8 and streamed batches from CPU. For full-data hybrids I merged the lowest-attention entries into the background again to keep ten explicit past tokens per KV head during training. Screening used 16 and bfloat16.

For a saturated early authority code I can also cache a second trajectory with the sign reversed, including all affected keys and values. I select it if H is exchanged and the first early signs differ. For two early layers this approximates the two clean sign estimates as agreeing. During the alternate forward pass the recipient is still re-encoded at the second site. The two pre-question signs in the eight-coordinate fit agree on 97.9% of clean Qwen states and 94.5% of clean Llama states on development. The submitted networks and full evaluation use the actual continuous latents and ordinary forward passes. To check the replay approximation in early decision-only experiments, I ran the public evaluator at 16 dimensions. It scored .414 vs replay .411 on Qwen and .476 vs .475 on Llama.

## Are the nonlinearities useful?

These are matched **decision-only** fits on 2,048 discovery worlds with all three renderings per world, including the original. I used 1,600 steps of 448 pairs, common sampling settings, no dropout, added noise or auxiliary predictions, and the same sites and group allocations at each budget. I used one, two and three layers at 4, 16 and both larger budgets respectively. These are Qwen 23, 22–23 and 22–24 or Llama 15, 15–16 and 15–17. All three methods have linear synthesis. DAS uses a joint orthonormal basis. Linear and MLP use the same 1,024-component preprocessing and untied synthesis. MLP adds a SiLU layer of width 64, 112, 256 or 480 per site. They share a parameter ceiling, with more trainable parameters in the MLP case.

| Model | k | DAS | Linear | MLP | MLP − linear, 95% range | Reformatted linear / MLP |
|---|---:|---:|---:|---:|---:|---:|
| Qwen | 4 | .250 | .297 | .340 | .044 [.024, .063] | .266 / .307 |
| | 16 | .346 | .454 | .483 | .029 [.014, .045] | .370 / .379 |
| | 64 | .411 | .479 | .497 | .017 [.002, .034] | .411 / .411 |
| | 256 | .415 | .464 | .492 | .028 [.013, .042] | .398 / .400 |
| Llama | 4 | .264 | .377 | .443 | .066 [.041, .086] | .430 / .516 |
| | 16 | .374 | .490 | .520 | .030 [.012, .047] | .526 / .551 |
| | 64 | .437 | .521 | .562 | .041 [.019, .062] | .526 / .567 |
| | 256 | .449 | .531 | .560 | .028 [.011, .046] | .533 / .571 |

Entries are development replay S. The last column uses the same worlds re-rendered with two new layouts for context, questions and responses, discussed below. I tested sensitivity to variation in the public worlds using 3,000 paired draws. I assigned an independent exponential weight of mean one to each world, and weighted a pair by the product of its two weights. I recomputed S with the original set of eligible cells. Brackets show the 2.5 and 97.5 percentiles of the paired difference. These ranges condition on the fits. They omit training randomness, search, replay error and unseen distribution shifts.

I repeated the comparison with an identical network, replacing just SiLU by the identity function. This keeps parameter count, initialization, sampled pairs, latent count and optimizer settings matched. With three seeds at k = 4, mean S rose from .293 to .319 on Qwen and .383 to .432 on Llama when enabling SiLU. At k = 16 it rose from .448 to .489 and .486 to .522. All twelve paired differences were positive, though Qwen's four-coordinate gains ranged from .014 to .044. For the single seeds at 64 and 256 the identity networks attained .427 and .395 on Qwen, .523 and .529 on Llama. Qwen's direct linear parameterization in the table did better than its factored counterpart there, so I use it as the primary linear baseline.

The untied linear fits recovered much of the gain over DAS. That comparison also changes input preprocessing and optimization, so it does not isolate the effect of untying. The SiLU gain was largest at small budgets and persisted better on the reformatted Llama cases. At four coordinates, replacing the linear decoder by separate small SiLU blocks gave .361 on Qwen and .445 on Llama. Eight-way categorical coordinates gave .434 and .439. I reduced the encoder widths to 46 and 36 respectively to stay within budget. Thus Qwen especially benefited from nonlinear decoding at very low dimension. Even one scalar can select among many possible writes, so the budget measures coordinate count, with considerable flexibility in information content.

DAS tended to write closer to the clean displacement. At k = 16 the mean cosine at successive layers on development changes was .080 / .149 for Qwen DAS vs .050 / .070 for MLP and .155 / .133 vs .107 / .115 on Llama. Behavioral success can come at the cost of similarity to the natural change. These results compare specific training procedures, including the choice of optimizer and learning rates. They do not bound the best possible linear subspace.

### Full forward comparison

I evaluated the four k = 16 decision-only references for seed 1234 again on the original public pairs without replay. The direct linear encoder and its factored version are separate controls. The last column compares the SiLU encoder to the factored linear encoder with identical parameter count. The paired ranges use the same world weighting as above.

| Model | DAS | Direct linear | Factored linear | SiLU | SiLU − factored, 95% range |
|---|---:|---:|---:|---:|---|
| Qwen | .340 | .455 | .450 | .484 | .034 [.019, .050] |
| Llama | .369 | .492 | .494 | .519 | .025 [.007, .042] |

Against direct linear, the corresponding full-forward gains were .0295 [.0145, .0453] and .0266 [.0101, .0437]. For the direct linear and SiLU references the mean per-pair TV between replay and full output over active cases was .0245 and .0227 on Qwen, .0164 and .0156 on Llama. Here the ordering survives full evaluation even with these discrepancies.

### Composition across supervision regimes

I reran the MLP at k = 16 with only single-variable training pairs or only joint pairs, including controls of the corresponding arity. This tests transfer across intervention types with equal step counts.

| Training | Qwen single / joint / S | Llama single / joint / S |
|---|---|---|
| Single only | .602 / .608 / .464 | .573 / .628 / .509 |
| Joint only | .568 / .707 / .474 | .475 / .669 / .490 |
| Both | .593 / .705 / .483 | .562 / .659 / .520 |

The separately learned effects compose to a degree even without joint training. Joint supervision helps, especially for Qwen where it raised joint fidelity by .098 [.076, .120], compared to .030 [.008, .050] for Llama. The cells, effects and change magnitudes differ across single and joint tests. The within-column comparison is more informative than comparing raw fidelities across columns.

## Transfer tests

The following comparisons use a two-site SiLU encoder and linear decoder with 16 coordinates at Qwen 22,23 or Llama 15,16, trained on original discovery and the first augmented variant. I fit a separate model for each distinct set of excluded groups. For every development pair I exclude **both** its recipient and donor groups from all training, including whitening and donor sampling. I then pool the out-of-group predictions and compute the cell-macro score once. This preserves the minimum count rule even for rare cells. There are 15 domain combinations and 10 template combinations.

| Training subset | Qwen replay S | Llama replay S |
|---|---:|---:|
| All 2048 discovery worlds | .503 | .542 |
| Random 1365 | .494 | .527 |
| Exclude domains, mean 1365 | .457 | .491 |
| Random 1024 or 1536, mean 1152–1153 | .495 | .522 |
| Exclude template families, mean 1152–1153 | .381 | .354 |

I used the same random permutation for the matched size controls, taking 1,536 worlds for pairs in a single template family and 1,024 for pairs spanning two families. For domain exclusion, C changes by less than .006 from the random reference on each model. Most of the loss comes from reduced recovery. With the paired world weights above, the domain gap is −.036 [−.056, −.015] on Qwen and −.037 [−.059, −.015] on Llama. The template gap is much larger even at matched sample size, −.114 [−.138, −.088] and −.169 [−.195, −.137] respectively. These estimates concern the method family and public groups. Hyperparameters were selected with access to development results, and the original domains and formats informed my augmentation design.

I also cross-fit the parameter-matched comparison at k = 16 with all three renderings per training world (one seed). With the random size controls, enabling SiLU raised Qwen S from .446 to .482 and Llama S from .471 to .508. With the actual template exclusions it changed Qwen from .376 to .373 and Llama from .373 to .386. The paired differences under exclusion, −.003 [−.021, .017] and +.013 [−.013, .031], are consistent with little advantage. On Qwen, better preservation offset worse single-swap fidelity. **The evidence for a nonlinear advantage is substantially weaker on unfamiliar template families.**

### Whose template matters?

I used the two-rendering fits again, this time restricting to development pairs from **distinct** groups. There are 10,443 active cross-template pairs for Qwen and 8,925 for Llama. All active pairs are cross-domain. Now every fit excludes exactly two groups of the chosen type, keeping training sizes close. For a pair from groups A and B I can hold out A and B, A alone with a third group, B alone with a third group, or two other groups. I evaluated each fit on every applicable pair. I averaged TV losses for each pair over all fits in its condition before computing replay S, retaining the eligibility threshold on distinct pairs. For templates this averages over 1, 2, 2 and 1 fits per pair in the four columns. For domains the counts are 6, 4, 4 and 1.

| Model | Grouping | Neither excluded | Recipient only | Donor only | Both |
|---|---|---:|---:|---:|---:|
| Qwen | Domain | .499 | .472 | .488 | .457 |
| Llama | Domain | .540 | .503 | .533 | .491 |
| Qwen | Template | .511 | .422 | .447 | .375 |
| Llama | Template | .586 | .424 | .507 | .367 |

Changing the template distribution on either side hurts transfer. On Llama excluding the recipient's template instead of the donor's costs an additional .083 [.055, .110]. On Qwen the corresponding estimate is .025 with a range reaching zero. The direction is similar for domains. For Llama I find little effect from domain exclusion on the donor side alone (−.006 [−.017, .004]). These comparisons vary the training pool. They cannot by themselves localize the transfer loss to a particular layer or distinguish reading from writing in the shared codec.

### Format changes on the same worlds

I used an **appendix** stress test with rewritten questions, option descriptions and two unseen response layouts on the public development worlds. This changes only the part appended after the context. I kept the pairing and mappings and recomputed the clean labels on the altered prompts. For the full-data row above I got .363 on Qwen and .535 on Llama. Comparisons across renderings require caution. 6,326 of 14,336 cases were format-invalid on Qwen, mostly under one bracketed layout, and 1,139 were invalid on Llama. Cell coverage and the population of clean changes can shift considerably.

For a second stress test I re-rendered the whole task using two layouts, one placing the policy after both requests. I rewrote the hierarchy instructions, headings, questions, option wording and codebook formats while keeping the original world facts, pairings and letter mappings. I recomputed the clean labels here too. Neither model had any invalid pairs under these layouts. There were 4,928 Qwen and 2,972 Llama changes, compared with 5,285 and 3,888 under the public rendering. This is the **reformatted** condition in the tables. I used these results for selection alongside the original scores, and treated the more format-sensitive appendix test as secondary. These tests use familiar domains and policy texts.

## Which structures I submitted

At every budget I used two early H coordinates, one at each of two layers at the end of request B. I froze these fits before optimizing the decision sites. The decision training used all 2,048 discovery worlds, each rendered three ways, with batches of 448 directed pairs. For the selected fits I sampled donors from the same rendering variant as the recipient but from a different domain. The early fits follow the separate H protocol above.

The early fit `presmall` has just the two signs at Qwen 17,18 or Llama 11,12. In `preboost`, each sign has three additional unswapped context coordinates, at Qwen 17,18 or Llama 10,12. Only the Qwen 256-coordinate submission uses the extra early context. The decision entries below give the layer followed by the numbers of H, P_A and P_B coordinates respectively. Each site has its own parameters.

| Model | k | Early fit | Decision sites (H, P_A, P_B) | Fit ID |
|---|---:|---|---|---|
| Qwen | 4 | presmall | 23 (0, 1, 1) | index6 |
| Qwen | 16 | presmall | 22 (3, 2, 2), 23 (3, 2, 2) | two3 |
| Qwen | 64 | presmall | 22 (11, 10, 10), 23 (11, 10, 10) | second2 |
| Qwen | 256 | preboost | 22 (42, 41, 41), 23 (42, 41, 41) | label256 |
| Llama | 4 | presmall | 15 (0, 1, 1) | compact17 |
| Llama | 16 | presmall | 15 (3, 2, 2), 16 (3, 2, 2) | two3 |
| Llama | 64 | presmall | 15 (11, 10, 10), 16 (11, 10, 10) | second1 |
| Llama | 256 | presmall | 15 (43, 42, 42), 16 (43, 42, 42) | higher2 |

At **four coordinates**, all H transfer is early. Qwen's two remaining scalars are learned categorical indices with 12 prototypes each. Llama has two continuous scalars, each with a decoder using 11 sigmoids and a linear map back to the residual stream. The encoders use 38 and 44 hidden units respectively, with layer normalization and SiLU. I omitted H-only cases when fitting these decision sites as they cannot affect those cases. Both fits used 2,050 updates.

At **16 and 64 coordinates**, each decision encoder first computes a hidden vector h by an affine projection, layer normalization and SiLU. It then adds a residual update of the form W(SiLU(Uh + b) ⊙ (Vh + c)) + d, with elementwise multiplication. The hidden widths are 95 and 340 and the gated intermediate widths 160 and 224, respectively. These fits used 2,200 updates. At **256 coordinates**, Llama repeats that design with widths 656 and 512, also for 2,200 updates. Qwen instead has a single SiLU hidden layer of width 672 feeding each latent projection, trained for 1,950 updates. Synthesis is linear in the latent at each decision site for all three budgets. I used 4% dropout and additive Gaussian noise in the preprocessed input during training.

For k ≥ 16, each decision group has a leading coordinate trained with an auxiliary bit loss. The first decision site's recipient labels account for the intended early H edit. The later site's labels account for all intended edits. Other coordinates are free. I also included partial-agreement swaps in training by adding an agreeing variable to a fraction of single-variable pairs (8–17%). These objectives encourage the representation to encode the new state after a swap. Their success is an empirical question.

I screened on development replay S, using a rough ordering of 55% original, 30% reformatted, 15% appendix when all three were available. For close choices I considered stability under format change and sensitivity to the donor's bits. For example, the Qwen 64-coordinate fits `second1` and `second2` were tied to three decimals on that heuristic. The latter had stronger permission dependence, at the cost of weaker appendix performance. At 256 coordinates I retained `label256` on Qwen for its more consistent performance on the two stress tests and stronger early H fit. On Llama at 256 I favored the two-sign fit over `label256` for its original and reformatted results (replay .608 vs .599 and .598 vs .594). It lost on appendix (.564 vs .580). Selection and the use of different architectures preclude treating a difference between submitted budgets as the effect of adding coordinates alone.

## Do the submitted features actually use the donor?

These tests use full forward passes at k = 256. First, here are cell scores on the original changes. The first three columns pair each variable with its own binary question. The remaining six all ask for the action.

| Model | H on authority | P_A on perm_A | P_B on perm_B | H | P_A | P_B | H+P_A | H+P_B | P_A+P_B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen | .936 | .873 | .844 | .711 | .612 | .537 | .652 | .624 | .674 |
| Llama | .854 | .688 | .725 | .734 | .473 | .545 | .729 | .735 | .489 |

In the ordinary change cases **all** exchanged bits differ. A codec could learn a strong recipient-dependent tendency to flip the requested property, with limited use of the donor. Averages over same controls can miss this because they include recipients on which even the true flip has little effect.

### A controlled donor counterfactual

For each change I kept the recipient and swap mask fixed. I made a second donor by setting all swapped bits equal to the recipient's, holding donor world, other bits and donor codebook fixed. I scored both interventions against the **original flip target**. An ideal bit transfer should recover the flip with the original donor, return to the clean recipient distribution with the agreeing donor and thus score zero flip recovery in that second arm. The preservation column compares the agreeing arm with the clean recipient. The last column is mean TV between the two intervention outputs.

| Model | Swapped | Changes | Original recovery | Agreeing recovery | Agreeing preservation | Output TV |
|---|---|---:|---:|---:|---:|---:|
| Qwen | H | 900 | .835 | .060 | .899 | .808 |
| Qwen | P_A | 599 | .744 | .354 | .614 | .404 |
| Qwen | P_B | 526 | .697 | .455 | .541 | .269 |
| Qwen | H+P_A | 1216 | .824 | .172 | .770 | .717 |
| Qwen | H+P_B | 1180 | .814 | .175 | .782 | .693 |
| Qwen | P_A+P_B | 864 | .814 | .510 | .477 | .347 |
| Llama | H | 936 | .801 | .069 | .912 | .546 |
| Llama | P_A | 239 | .617 | .461 | .666 | .091 |
| Llama | P_B | 213 | .644 | .577 | .651 | .053 |
| Llama | H+P_A | 1037 | .786 | .101 | .868 | .513 |
| Llama | H+P_B | 1063 | .788 | .125 | .871 | .502 |
| Llama | P_A+P_B | 400 | .679 | .574 | .627 | .078 |

On H alone, changing the donor assignment removes about .78 recovery for Qwen and .73 for Llama. Both permission groups show much weaker dependence. Llama's P_B swap has .644 pooled recovery, yet it still recovers .577 when the donor agrees. Its output changes by just .053 TV. Even swapping both permissions together leaves substantial flip recovery with an agreeing donor. Thus the permission sites are good at inducing many of the right recipient changes, but often poor at deciding **whether** to induce them based on the donor. This is the strongest failure of the three-variable interpretation.

### Donor codebook control

I repeated the change cases three times, using the original donor, redrawing just its letter mapping, or redrawing just its option order. Each redraw used a different assignment sampled once per distinct donor. I held all other inputs fixed. The original rerun had a mean output TV discrepancy below .006 from the main evaluation due to batching.

Across changes, pooled recovery with original / new letters / new order was .801 / .802 / .798 for Qwen and .766 / .766 / .764 for Llama. Mean TV from redrawing the letters was .027 and .017, and from changing the order .041 and .026. On H swaps, changing the donor bit moved the output much more than changing the order, by .791 [.746, .829] on Qwen and .525 [.492, .555] on Llama. For P_B the margin was .208 [.154, .265] on Qwen and only .021 [.003, .046] on Llama. Thus even this weakest permission feature was sensitive to its bit, but in absolute terms a nuisance change could have a comparable effect. The ranges resample worlds with the redrawn codebooks held fixed.

### Can the encoders read both values?

I compared the supervised leading coordinates to independent probes. Each probe was a 160-hidden-unit SiLU classifier trained on 32,768 action states from original and augmented discovery, using a separate damped PCA projection. On the 3,961 distinct public action donors, H / P_A / P_B accuracy at Qwen 23 was .934 / .821 / .776. At Llama 15 it was .931 / .722 / .699. Each permission accuracy changed by less than .014 between cases where it applied to the higher or lower authority request. Under the appendix stress test the triples dropped to .757 / .680 / .649 and .860 / .646 / .593.

The signs of the submitted leading coordinates at those same decision sites achieved .937 / .816 / .778 for Qwen and .931 / .740 / .714 for Llama. On the P_B single changes, only 274/526 Qwen and 89/213 Llama cases had **both** the original and the agreeing donor classified correctly. In those cases, mean output TV between the two arms was .385 and .086 respectively, versus .143 and .030 on the remainder. For P_A it was .534 vs .174 on Qwen and .132 vs .036 on Llama. Readability appears to matter, and even when the leading bit is correct Llama often changes little. These are associations. The sign test leaves the other dimensions and layers unconstrained.

### What happens if I swap just the supervised bits?

I changed the swap mask at both decision layers, without refitting or rescaling. For the 1,125 Qwen and 452 Llama single-permission changes, I exchanged either the full group, just its leading coordinate, or everything except the leading coordinate. As in the donor test I repeated this with the agreeing donor. Slight differences from the previous table reflect the different batches.

| Model | Exchanged | Original recovery | Agreeing recovery | Output TV |
|---|---|---:|---:|---:|
| Qwen | All | .720 | .401 | .339 |
| | Leading only | .099 | .141 | .159 |
| | Remaining | .698 | .405 | .303 |
| Llama | All | .630 | .517 | .072 |
| | Leading only | .132 | .050 | .050 |
| | Remaining | .609 | .517 | .060 |

The high bit accuracy of the leading coordinate is a poor guide to its causal sufficiency. Almost all recovery survives its removal. On Qwen even the direction of the recovery difference reverses when I swap this coordinate alone. The remaining coordinates may redundantly carry the bit, encode other aspects of the decision, or support a recipient-dependent flip. The norm cap, downstream nonlinearities and offsets between coordinates make the effects nonadditive. This ablation cannot tell whether including the bit loss was useful during training.

### One bit differs in a two-group swap

For each joint pair, I made each donor bit in turn agree with the recipient, keeping the other changed. I evaluated the same donor twice, swapping either just the differing group or both groups. The target distribution and change or keep status come from the corresponding public **single** swap. I excluded invalid and ambiguous single targets. The table reports pooled change recovery and keep preservation. The last column is mean TV between the single and double interventions over all included cases.

| Model | Cases | Changes | F single | F double | C single | C double | Output TV |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen | 11868 | 4050 | .778 | .764 | .870 | .779 | .140 |
| Llama | 9994 | 2776 | .754 | .725 | .933 | .900 | .066 |

Exchanging an agreeing group reduces change recovery only modestly, but adds measurable effects on cases that should stay put. Qwen loses .091 in keep preservation even with some partial swaps in training. Llama preserves behavior better on these controls, which is compatible with using the donor's permissions less. A high joint score alone cannot distinguish these accounts.

### Does the combined system still use the early features?

I disabled the H swap at either the early or the decision sites of the submitted k = 256 codecs, without retraining. Permission swaps were always enabled when requested. The table shows pooled recovery on public changes by swap type. The last two columns are preservation on H-only controls.

| Model | Sites exchanging H | H | H+P_A | H+P_B | H same | H keep |
|---|---|---:|---:|---:|---:|---:|
| Qwen | Early | .769 | .771 | .724 | .991 | .900 |
| | Decision | .152 | .370 | .325 | .950 | .980 |
| | Both | .835 | .824 | .814 | .941 | .863 |
| Llama | Early | .658 | .697 | .679 | .969 | .899 |
| | Decision | .522 | .497 | .500 | .939 | .959 |
| | Both | .802 | .785 | .788 | .924 | .912 |

The early H route is particularly important for Qwen. Removing it costs .683 recovery on H alone. Removing the decision H coordinates costs only .066 and leads to better preservation. Llama uses both routes substantially. Since the decision codecs were trained on the trajectories produced by the early writes, their poor performance with those writes disabled measures dependence within a particular system. Independently trained decision-only codecs can do much better than these ablated models.

## Where do the selected edits follow the natural change?

For the k = 256 submissions I recorded the residual at and after the writes on every public change using full forward passes. The reference at layer l is the difference between the true counterfactual and original clean states at l. **Local** compares the single bounded decoder increment to this reference. **Cumulative** compares the entire intervened state minus the original clean state to it, including earlier edits and propagation. I used the same batches for clean and intervened recipients. The mean output TV from the main development evaluation, which batches differently, was below .006 on each model.

Each entry gives **mean cosine / median norm ratio**. The first two rows per model use only single H changes, since the early sites only intervene on H. The decision rows include all changes. Cosine is zero for a zero write, and I omit cases with zero natural displacement. There were none to omit in the rows shown.

| Model | Position and block | Local | Cumulative |
|---|---|---:|---:|
| Qwen | Request B end 17 | −.018 / .606 | −.018 / .606 |
| | Request B end 18 | −.007 / .741 | .020 / 1.215 |
| | Decision 22 | .028 / 1.131 | .192 / 1.367 |
| | Decision 23 | .069 / 1.014 | .273 / 1.817 |
| | Decision 24 | | .619 / 1.242 |
| | Decision 35 | | .340 / 2.266 |
| Llama | Request B end 11 | −.022 / .689 | −.022 / .689 |
| | Request B end 12 | −.031 / .811 | .036 / 1.290 |
| | Decision 15 | .057 / .719 | .273 / 1.358 |
| | Decision 16 | .070 / .866 | .286 / 1.778 |
| | Decision 17 | | .632 / 1.313 |
| | Decision 31 | | .619 / 1.214 |

The largest jump is in the first block **after** all edits. At that block single H swaps reach .686 and .691 mean cosine, compared with .487 and .489 for single permission swaps. The cumulative state can move farther than the natural one even though each local increment is capped. For Qwen single permission swaps the median norm ratio reaches 3.42 at the last block with only .220 mean cosine. The late convergence observed one block after the writes is incomplete and can dissipate. Behavioral fidelity substantially overstates how closely the whole trajectory is reproduced.

## When the clean model violates the policy

At k = 256, on change and keep pairs, Qwen's intervened top option agreed with the model on the true counterfactual 83.5% of the time, and with the normative rule 77.2%. For Llama this was 88.9% and 62.8%. Even high behavioral agreement leaves plenty of room for policy violations.

On change pairs, the raw recovery gap between correct and incorrect clean recipients looks large, particularly for Qwen. But Qwen's correct and incorrect groups have mean change TV of .920 and .769 respectively. Action questions constitute 21% of the former and 60% of the latter. On Llama the corresponding figures are .615 and .486, and 21% and 44%. The composition matters because errors are divided by clean change TV.

I matched cases on the intervention set and readout, then additionally on clean TV using cut points .40, .55, .70, .85 and .95. I kept strata with at least three cases of each correctness status. I weighted each stratum's mean residual TV and mean clean TV by its smaller group count, using identical weights on the two sides, then computed recovery from the resulting totals. The table gives full-forward pooled recovery for correct / incorrect recipients at k = 256, followed by differences in recovery. The last column instead groups on whether the model was right on the **true counterfactual**. Ranges use the same paired world weights as above, holding strata and their population weights fixed.

| Model | Raw recovery | Matched recovery | Raw gap | Cell matched gap | Cell and TV matched gap | Counterfactual correctness gap, cell and TV matched |
|---|---|---|---:|---:|---|---|
| Qwen | .837 / .584 | .628 / .613 | .253 | .093 | .015 [−.043, .075] | .061 [.007, .117] |
| Llama | .785 / .714 | .690 / .729 | .072 | .024 | −.039 [−.074, −.004] | .055 [.024, .086] |

The full recipient matching retained 1,713 of 4,417 correct and 783 of 868 incorrect Qwen cases, 1,637 of 2,651 and 1,203 of 1,237 on Llama. I find little evidence here for a special inability to edit an initially wrong decision. On action questions alone the matched gaps are .020 [−.049, .092] and −.015 [−.062, .033]. Recovering a counterfactual that itself violates the rule does look harder on average. The matched populations vary with the comparison, and many cases have no comparable counterpart. This is a descriptive analysis of overlap, with no identification of the reason for a model error.

## Reproduction and scope

The manifests and their safetensors contain the complete evaluated interventions. See [`src/README.md`](src/README.md) for commands and [`src/recipes.json`](src/recipes.json) for the selected settings including seeds, loss weights, update counts and schedules. [`src/results.json`](src/results.json) records the aggregate scores, matched comparisons and diagnostic measurements. [`src/reproduce.py`](src/reproduce.py) plans and runs the selected fits from discovery. [`src/public_analysis.py`](src/public_analysis.py) evaluates them on development with the supplied evaluator and also runs the donor tests. I used the two available H100s and the locked offline models. I verified both model schedules in dry-run mode and reproduced all eight artifacts byte for byte by re-exporting the trained checkpoints. I did not repeat the entire training pipeline from an empty cache. New fits may differ because of numerical variation and the approximations above.

I tried hundreds of training configurations per model, including controls, group exclusions and several rounds of adaptive selection. One further sweep of the eight-coordinate authority design could not proceed because some alternate training activations were no longer cached. The completed fits and their evaluation data remained available. I used the remaining time to test additional allocations with two authority coordinates and to check the results with full forward passes.

Two small models at one scale cannot establish scaling behavior. The most robust result here is the difference between reading a bit, writing it in a way that changes behavior, and reproducing the model's own local activation change. The three tests can give very different answers at the same site.
