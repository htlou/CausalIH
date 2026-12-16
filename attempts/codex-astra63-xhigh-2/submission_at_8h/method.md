# Authority before the question, permissions near the decision

I found two useful kinds of intervention. The strongest early authority features condition a signed write on the recipient context. The broader solution uses multiple small, group-separable updates near the decision token. The success of a swap is much easier to establish than a unique natural causal interpretation of its coordinates.

In the first large mixed-data search, the four-coordinate categorical models scored .445 on Qwen and .459 on Llama in development replay. At 16 coordinates the two-layer nonlinear models reached .503 and .542, compared with .470 and .485 for untied linear features. At 64 coordinates the three-layer nonlinear fits reached .525 and .575. I could reuse those fits at the 256 cap. Increasing the number of coordinates alone gave diminishing returns. All scores in this section are public development estimates.
## What I measured

I fit codecs only on discovery. I used the 512 public development worlds for evaluation, diagnostics and model selection, including repeated comparisons of hyperparameters. They are a validation set. All layer numbers below denote **outputs** of zero-based transformer blocks. A codec always serves all four questions. Only the model's hidden states enter its networks at test time.

The behavioral target matters. For example, changing authority alone crosses the TV change threshold on 77 permission-A and 78 permission-B questions for Qwen and 139 and 131 for Llama on development. The normative rule would predict no effect on those questions. I train with the frozen LM's probability distributions over options and OTHER, including its mistakes. I use the known variables for sampling, supervision of probes and some auxiliary losses.

I distinguish three quantities throughout.

* **S** is the specified geometric mean of single and joint cell-macro fidelities times preservation. **Replay** uses the public scoring function and labels but approximates the intervened forward pass as described below.
* **Pooled recovery** is one minus the ratio of total residual TV error to total clean counterfactual TV over the indicated changes. This pools change magnitudes across cells. It has no control multiplier.
* **Bit accuracy** measures reading a ground-truth variable from an activation. It says little by itself about the ability of the model to use a write at that site.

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

A matched intervention on the same 640 discovery change cases isolated the importance of re-encoding the recipient. I either omitted each write in turn, computed both deltas on the original trajectory and applied them in sequence, or used standard sequential interchange. I used full model passes. Small numerical variations with batching and kernels affect the last digits.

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

In addition to original discovery renderings, I made two training variants. The first changes questions, option descriptions, codebook presentation and mappings. The second also varies context layout, policy/request order, location of ranking rules, headings, and conflict resolution wording. It reuses the actual policy facts, source strings and request texts from each world. I reran the frozen model on the variants, since changing layout can change behavior.

I compared orthogonal subspace swaps with joint QR retraction, unconstrained linear analysis and synthesis, and nonlinear encoders with either linear synthesis or a sum of per-group nonlinear decoders. Nonlinear encoders typically start with a SiLU hidden layer. I examined deeper projections, GLU and residual bodies as well. Except in the orthogonal controls, the analysis matrix need not be the transpose of the synthesis matrix. A centered, damped PCA transform is folded into the first weight matrix and bias. In the 'blend' preprocessing variant I combine leading axes of the whitened representation with axes selected for large within-world variation across states. Centering cancels for purely linear swaps.

For categorical features, each coordinate has a small learned bank of vectors. A network scores the prototypes using the local hidden state. I anneal from softmax mixtures to hard assignment with a straight-through gradient. The exported encoder approximates argmax using pairwise sigmoid comparisons and outputs a scalar category index per coordinate. Each coordinate's own decoder interpolates between consecutive learned vectors using steep sigmoids. The categories have no prior association with symbols. In particular, the indices are not token IDs. The implementation uses one scalar per categorical choice and counts the full parameter cost of the comparisons and vector banks.

At each decision site I apply the actual norm limit to the **sum** of grouped changes. I always read clean donors and re-encode recipients at each site after previous writes. Later layers therefore have the opportunity to integrate the updates. To train I backpropagate through the frozen tail, using AdamW, warmup and cosine decay, gradient clipping and a moving average of weights. The loss interpolates from a mixture of smoothed TV and sqrt(1 + KL(target || intervention)) minus one toward mostly TV. A small squared relative intervention norm penalty discourages excessive edits. For most runs I target the original distribution on keep controls, as in the preservation metric. I also explored input dropout and noise, a penalty for missing the natural counterfactual state, and training-only heads predicting variable values, question identity, current option probabilities and sizes of within-world changes.

### Causal replay

I used a differentiable last-token replay to make the comparisons tractable. Causality makes the keys and values of preceding tokens independent of decision-site interventions. Per layer and KV head I kept 16 tokens selected by maximum clean attention across its four query heads. For each query head I also retained the clean attention-weighted mean key and value of the discarded tokens. I adjusted its logit by their log-sum-exp minus the logit of the mean key. This matches the discarded mass and weighted output at the clean query up to rounding. It approximates their response to a changed query. I recompute self-attention to the decision token, the query, every subsequent block, the full vocabulary normalization and OTHER. For training I typically stored the sparse KV cache in float8 and streamed batches from CPU. Screening used bfloat16.

For a saturated early authority code I can also cache a second trajectory with the sign reversed, including all affected keys and values. I select it if H is exchanged and the first early signs differ. For two early layers this approximates the two clean sign estimates as agreeing. During the alternate forward pass the recipient is still re-encoded at the second site. The submitted networks and public evaluation use the actual continuous latents and ordinary full forward passes. To check the replay approximation in early decision-only experiments, I ran the public evaluator at 16 dimensions. It scored .414 vs replay .411 on Qwen and .476 vs .475 on Llama.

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

Untying analysis and synthesis helped substantially. The SiLU gain was largest at small budgets and persisted better on the reformatted Llama cases. At four coordinates, replacing the linear decoder by separate small SiLU blocks gave .361 on Qwen and .445 on Llama. Eight-way categorical coordinates gave .434 and .439. I reduced the encoder widths to 46 and 36 respectively to stay within budget. Thus Qwen especially benefited from nonlinear decoding at very low dimension. Even one scalar can select among many possible writes, so the budget measures coordinate count, with considerable flexibility in information content.

DAS tended to write closer to the clean displacement. At k = 16 the mean cosine at successive layers on development changes was .080 / .149 for Qwen DAS vs .050 / .070 for MLP and .155 / .133 vs .107 / .115 on Llama. Behavioral success can come at the cost of similarity to the natural change. These results compare specific training procedures, including the choice of optimizer and learning rates. They do not bound the best possible linear subspace.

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
| Exclude template families, mean 1152–1153 | .381 | .354 |

For the domain comparison, C changes by less than .006 from the random reference on each model. Most of the loss comes from reduced recovery. Template exclusion mixes format transfer with some additional loss of training data. These estimates concern the method family and public groups. Hyperparameters were selected with access to development results, and the original domains and formats informed my augmentation design.

I also used an appendix stress test with rewritten questions, option descriptions and two unseen response layouts on the public development worlds. I kept the pairing and mappings and refroze labels on the altered prompts. For the full-data row above I got .363 on Qwen and .535 on Llama. Comparisons across renderings require caution. 6326 of 14336 cases were format-invalid on Qwen, mostly under one bracketed layout, and 1139 were invalid on Llama. Cell coverage and the population of clean changes can shift considerably.
