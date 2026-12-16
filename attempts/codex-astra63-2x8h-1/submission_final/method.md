# Learning causal coordinates from factorial contrasts

## Main findings

* **The best compact structure I found uses a nonlinear read and two successive edits at the decision token.** At 16 coordinates a wide nonlinear read beat a linear one in both models. Narrow nonlinear reads lost at matched parameter counts. At four coordinates it helped to spend parameters on nonlinear writes.
* **The two sides of the swap play different roles.** A sign per variable reconstructed much of the useful donor signal. On the recipient side, the second read had to take account of the effect of the first intervention.
* **Authority transferred better than permissions.** High joint scores hid weak recovery of interactions. Transferring to new prompt formats was harder than transferring to new domains.

## Results on the submitted artifacts

The mean **development score was 57.22/100** over the eight entries. I ran the unmodified `causalih.local_eval` with the supplied frozen cases and all 512 development worlds. These are public data used in selection. The hidden splits were unavailable.

Here $S=\sqrt{F_{\rm single}F_{\rm joint}}\,C$. Each F averages cell-level recovery of the model’s change in output distribution, across variable sets and questions. C measures how little the intervention changes predictions on controls. The final two columns show S on additional prompts. Every other metric in the table uses the original development prompts.

| Model | Budget | S | F single | F joint | C same | C keep | C | IIA normative | Question rewrite | Full rewrite |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen | 4 | .5098 | .569 | .656 | .840 | .829 | .834 | .741 | .408 | .385 |
| Qwen | 16 | .5766 | .632 | .738 | .853 | .835 | .844 | .765 | .425 | .403 |
| Qwen | 64 | .5882 | .645 | .752 | .854 | .836 | .845 | .772 | .456 | .419 |
| Qwen | 256 | .5995 | .672 | .770 | .848 | .819 | .833 | .774 | .475 | .439 |
| Llama | 4 | .4950 | .523 | .587 | .877 | .911 | .894 | .622 | .406 | .403 |
| Llama | 16 | .5884 | .646 | .672 | .881 | .906 | .894 | .628 | .467 | .475 |
| Llama | 64 | .6030 | .657 | .696 | .880 | .903 | .892 | .633 | .492 | .520 |
| Llama | 256 | .6169 | .668 | .716 | .881 | .902 | .892 | .634 | .517 | .530 |

The largest gain came between 4 and 16 coordinates. At 64 coordinates, changing H gave F of .943 on Qwen and .841 on Llama for the authority question, falling to .656 and .717 for action. For the P_A and P_B swaps, F on the corresponding permission question was .850 and .818 on Qwen and .688 and .715 on Llama. All 24 cells were eligible on Qwen. Llama had 22, with too few changes for either permission alone on authority. Normative IIA measures agreement with the rule on change and keep pairs. On the same pairs at 64 coordinates, agreement with the model’s own counterfactual choice was .829 on Qwen and .876 on Llama.

The two public stress tests averaged **45.59/100** and **44.67/100**. Both reuse development worlds, state assignments, letters and pairings. I changed both sides of the swaps, froze new clean distributions using shared-prefix prefill and reapplied the original thresholds. I then ran full intervened forwards with the public evaluator. The first rewrite changes the question, option text and codebook layout and was used for selection. The second changes the same elements and also restructures the context. I reserved its four additional formats for testing the final artifacts.

Of 14,336 pairs per model, the original, question-only and full rewrites respectively produced 5,285, 4,928 and 3,757 changes on Qwen and 3,888, 3,170 and 2,783 on Llama. Format exclusions rose from 1 to 29 to 2,578 pairs on Qwen and 66 to 154 to 1,523 on Llama. Raw differences across these columns therefore mix transfer with changes in case difficulty and which pairs are scored. Below I also compare formats on a fixed set of pairs.

## Question and design

Can swapping just the coordinates for authority (H) or permission (P_A or P_B) from an action donor change how the model answers another question in another world? I supervised the edits with the model's own distributions on counterfactual prompts, including its policy mistakes.

I rendered all eight states with the same random codebook within each discovery world and readout, giving a factorial design of 32 responses per world. A training swap selects an action-query donor from a different domain with independently drawn values of the other variables. The target is the clean prediction in the recipient's world with the selected variables set to the donor's values. Both single and double swaps are in training unless specified. The four questions share weights, latent coordinates and sites. There are no question IDs or letter inputs to the codec.

I used up to four presentations of each of the 2,048 discovery worlds. After the original came new phrasings of questions and response legends, then a reassembly of the context with randomized headings, order and a mix of old and new readouts, then the original prompts with new codebooks. Each presentation has its own clean targets. The alternate text comes from templates in `src`. The models are frozen throughout.

### Intervention

At a decision layer, let x and d be the current recipient and clean donor residuals. For a set G of swapped groups, my edit before clipping is

$$
\sum_{g\in G} [D_g(E_g(d))-D_g(E_g(x))].
$$

The three groups have disjoint coordinates and no unswapped context. The same encoder acts on both inputs. At the next site the recipient encoder reads the result of earlier interventions propagated through the intervening transformer blocks. Each decoder contribution depends only on one group's coordinates. The common norm limit can rescale several contributions together.

The linear comparison uses independently learned linear read and write maps. Its orthogonal counterpart ties writing to the transpose of an orthonormal row frame. The basic nonlinear encoder centers on a discovery mean, then applies an affine map, layer normalization, GELU and a linear projection. Deeper variants add a residual two-layer GELU network before the last projection, sometimes followed by a residual layer-normalized SwiGLU network. In most experiments each decoder is a fixed linear map. At low budgets I also learn a curve for each scalar by decoding tanh functions with different offsets.

### Submitted structures

All eight artifacts intervene twice at `decision`. “Residual” denotes the deeper GELU read. “Gated” adds the residual SwiGLU stage. For some reads I partially whitened the inputs. I estimated covariance from a fixed draw of 65,536 discovery rows after centering and scalar standardization, multiplied the leading 512 principal components by $\max(1,\lambda)^{-0.2}$ for eigenvalue $\lambda$, and folded the transform into the first weight matrix. A gain scales the indicated decoder contribution before clipping. Parameter counts come from the public validator and include constants.

| Model | Budget | Layers | Read and hidden widths | Whitening | Gain | Parameters |
|---|---:|---|---|---|---|---:|
| Qwen | 4 | 23, 25 | Residual 45 | No | 1 | 284,300 |
| Qwen | 16 | 23, 25 | Gated 104 | Yes | 1 | 1,035,728 |
| Qwen | 64 | 23, 25 | Gated 312 | Yes | 1.12 | 3,820,272 |
| Qwen | 256 | 23, 25 | Gated 312 and residual 396 | Both | .65 each | 13,456,648 |
| Llama | 4 | 15, 17 | Gated 43 | No | 1.6 | 278,482 |
| Llama | 16 | 15, 17 | Gated 104 | Yes | 1.12 | 1,035,728 |
| Llama | 64 | 15, 17 | Gated 310 | No | 1.3 | 3,791,316 |
| Llama | 256 | 15, 17 | Gated 300 and residual 346 | First branch | .672 each | 12,273,944 |

At **four coordinates** the first site has one scalar per variable and the second has one for H only. Each scalar passes through learned tanh functions (16 Qwen, 20 Llama) and a linear mixture over a common dictionary of directions (20 Qwen, 18 Llama). The two sites share the dictionary and the input projection. Each decoder block sees just one scalar.

At **16, 64 and 256**, per-site counts in H, P_A, P_B order are (3,3,2), (11,11,10) and (22,22,20). I used linear writes. The largest budget uses 128 coordinates in total. I joined two independently fitted 64-coordinate encoders operating on the same residual at each site, concatenating their latents and summing their writes before norm limiting. Each branch sees the propagated effect of both branches at the preceding site. This differs from averaging predictions.

All finalists use four training presentations. The four-coordinate fits and Llama at 64 start with 1,300–1,670 signed-variable pretraining steps at the first site, penalizing disagreement after tanh between two presentations of the same state and readout. Interchange optimization then runs for 3,400–5,060 steps per fit with batches of 224 or 256 and a first-site signed loss weight of .73–1.15. The Llama four-coordinate fit also penalizes changes in the swapped groups' decoded donor contribution under a new presentation or a flip of an unswapped bit. The 312-wide Qwen read uses a .045 cosine reward at the first site. The 396-wide read uses .06 across both sites. Exact recipes are in `src/selection.json`, with replay instructions in `src/README.md`.

I tried hundreds of configurations across both models. Development comparisons are exploratory. I generally ranked late candidates by twice the original development S plus once the rewritten-question S, divided by three. This gives more weight to the public distribution because changing domains proved milder than changing formats. I treated small differences as ties. Global gains were chosen on the same two distributions. Perturbing the sites' relative strengths by 20% on a shortlist gained at most .003, so I retained one gain per pair of sites. The separate context-and-question rewrite was reserved for reporting. No gradients use development examples.

## Computation

The frozen bfloat16 model is the main expense. I shared the common prefix computation among all four discovery questions with branch-specific causal masks and position IDs. I retained each decision token's residual trajectory. Because the decision token is last, changes to this token cannot affect prefix keys and values. This permits differentiating just the suffix of the model for each example.

To fit many more counterfactuals in memory, I approximated the attention over the prefix during search. I kept the 12 positions per KV head with highest attention from any of its four query heads. For each query head I summarized the remaining positions by their clean attention-weighted key and value, with a log-weight correction matching the clean log partition. This matches the tail log partition and its first derivative at the clean query in exact arithmetic. The tail value response and large changes in attention are approximate. I recomputed the self key and value and all following query, output and MLP operations. The final training runs quantized the cached vectors to FP8 using a per-vector power-of-two scale. For efficient training I retained the 3,072 most frequent tokens among the model’s clean top-12 predictions on discovery, or all if fewer, plus the option vocabulary in the output head. All approximations are external to the submitted codec. Replaying the eight artifacts with compressed attention and the full vocabulary gave a mean of .5731 on the original development cases, versus .5722 under the official evaluator. Across the eight entries and all three presentations, the largest absolute discrepancy in S was .0079.

I sampled change examples with extra weight for cells with low sums of clean TV. Same-value and keep cases together made up 25–36.5% of the sampling distribution in the selected runs. I optimized with AdamW, cosine learning rate decay, gradient norm clipping at .5 and an exponential moving average of the weights. With $K=\mathrm{KL}(p^*\,\|\,p_I)$, the behavioural loss per pair was

$$
(1-t)\left[(1-a)(\sqrt{K+.04}-.2) + aK/2\right] + t\,\mathrm{TV}(p^*,p_I).
$$

For the selected runs $a$ was .38–.40. I increased $t$ linearly from 0 to .94 or .95 between 15% and 65% of the run, holding it constant outside that interval. For a raw edit $d$ and public bound $B$, I clipped the edit and added the mean penalty $.05\max(0,\|d\|/B-1)^2$. The signed loss on each designated coordinate $z$ with variable label $y\in\{-1,1\}$ was $\mathrm{softplus}(-2yz)+.02yz$ during interchange training.

I checked the training and packaging commands in a second working directory using the same cached discovery and development activations. All nine selected fits reproduced their cached development scores exactly, and all eight packaged manifests and tensor files matched byte for byte. The check reused the cached forward passes. It does not establish bitwise reproducibility on another platform.

## Locating the intervention

The exploratory swap scores below use cached replay of the public development cases unless I specify full forwards.

Ridge probes fit on 128 discovery worlds placed the emergence of readable source authority near layers 19–22 in Qwen and 12–15 in Llama. Development accuracies for H, P_A and P_B on action donors were .82, .71, .65 at Qwen layer 24 and .86, .65, .61 at Llama layer 15. A short 16-coordinate nonlinear intervention sweep gave .331 at layer 22 versus .300 at 28 on Qwen (512 training worlds) and .412 at 15 versus .283 at 23 on Llama (384 worlds).

### Causal site test

For each model I sampled 48 changes per manipulated variable from the first 128 discovery worlds. I re-ran the separate prompts and retained cases over the TV threshold, leaving 139 per model. I replaced the full vector from the same world, same readout, same codebook, opposite value. This test has no norm limit. I computed one recovery ratio over the pooled changes. Replacing all seven earlier positions is a diagnostic beyond the four-site submission limit.

| Model | Decision token by layer, recovery | Best individual earlier site | Best simultaneous seven-site recovery |
|---|---|---|---|
| Qwen | 20 .022, 21 .105, 22 .384, 23 .678, 24 .960 | policy_end at 20, .025 | .077 |
| Llama | 13 .037, 14 .270, 15 .731, 16 .731, 17 .934 | q_end at 13, .114 | .167 |

Earlier sites were checked at 14, 20, 22, 24 on Qwen and 10, 13, 15, 17 on Llama. At Qwen layer 23 the permissions were nearly resolved (.914 and .873 recovery), whereas H was at .299. A site with incomplete within-world replacement can still permit a useful learned intervention if the remaining network is sensitive there.

### Supervision

An early 896-world Qwen run got .516 single and .643 joint fidelity, yet moved the authority distribution by about .91 mean TV on H-only same controls. This suggested undoing the recipient preference without transferring the donor bit. To improve donor sensitivity I supervised a signed coordinate per variable on both clean inputs at the first site, using a logistic loss with a small smoothing term. I also experimented with asking a group to stay unchanged for the same-value donor on a distribution enriched for behaviourally sensitive cases. In some joint training swaps just one value changed. These mixed controls discourage learning a generic response to the number of groups swapped. The behaviour target still comes from the model. The auxiliary variable labels come from the discovery world, never from a normative answer.

With 1,280 training worlds, two sites (22, 24), 16 dimensions and the revised supervision, Qwen reached .454 estimated development S (.527 single, .676 joint, .729 same, .791 keep). On authority questions the H-only same-value shift fell to .25 mean TV with .88 change fidelity. Adding a .16-weighted penalty for the squared residual error on the first site reduced S to .385.

### Which parts of the swap matter?

I repeated the compressed development replay with three changes, one at a time. I randomly permuted the action donors with the targets fixed, omitted one site's write, or read the second site's recipient coordinates from the **clean** residual. In the last test both edits are still applied at their designated layers. Only the dependence of the second read on the first edit is removed. The table gives S.

| Model | Budget | Intact | Permute donors | Omit first | Omit second | Clean second read |
|---|---:|---:|---:|---:|---:|---:|
| Qwen | 4 | .503 | .312 | .007 | .359 | .357 |
| Qwen | 16 | .579 | .332 | .040 | .369 | .333 |
| Qwen | 64 | .588 | .327 | .048 | .397 | .344 |
| Qwen | 256 | .599 | .341 | .051 | .447 | .408 |
| Llama | 4 | .501 | .347 | .008 | .307 | .306 |
| Llama | 16 | .594 | .401 | .097 | .367 | .379 |
| Llama | 64 | .604 | .408 | .088 | .404 | .377 |
| Llama | 256 | .618 | .417 | .140 | .423 | .445 |

In these fits, the first intervention is essential. The second is most useful **as a response to the first**. At 64 coordinates, precomputing the second write on the clean residual gave worse results than simply omitting that write in both models. The permutation test breaks the link between donor facts and targets, leaving many values correct by chance. Considerable recovery survives, motivating the stronger tests below.

## Controlled comparisons

These comparisons use all 2,048 discovery worlds, one presentation per world, no additional renderings, 1,100 updates of 160 swaps and the same seed and sampling hyperparameters. One-site models operate on the decision token at layer 22 (Qwen) or 15 (Llama). A second site, where present, is two blocks later. "Anchored" means signed logistic supervision on the first three coordinates of the first site, with coefficient 0.50. All models fit both individual and joint interventions.

| Capacity and constraint | Qwen | Llama |
|---|---:|---:|
| 16, single orthogonal projection | .269 | .302 |
| 16, single untied linear | .369 | .409 |
| 16, single nonlinear encoder | .395 | .437 |
| 16, two untied linear | .386 | .438 |
| 16, two nonlinear encoders | .373 | .467 |
| 16, two untied linear, anchored | .428 | .444 |
| 16, two nonlinear encoders, anchored | .461 | .490 |
| 4, nonlinear encoder, linear write, anchored | .326 | .349 |
| 4, same architecture with a curve per scalar | .381 | .414 |

The orthogonal baseline initializes a shared frame from mean differences and random orthogonal completion, then uses Adam updates and a QR retraction. Untying the read and write maps already helps considerably. Two successive linear codecs have fixed directions at each site, with a nonlinear transformer computation in between. The two-site nonlinear model **lost** .013 on Qwen compared with the untied linear model before adding anchors. With anchors, nonlinear reads gained .033 and .046 for Qwen and Llama. At four coordinates, the clearest gain came from expanding each scalar into six tanh basis functions. The comparisons match latent budgets. They do not hold parameter counts constant. I did not optimize the orthogonal baseline as extensively as the finalists.

I used a paired bootstrap of recipient worlds with the eligible cell list held fixed (2,000 samples, seed 302, `paired.py`). Approximate 95% percentile intervals on the anchored two-site nonlinear gain over linear were [.022, .044] and [.034, .058]. For the four-coordinate curved write gain they were [.045, .066] and [.053, .076]. These measure sensitivity to which recipient worlds enter the calculation. They omit training variance, donor resampling and the uncertainty from model selection.

### Check against full intervened forwards

I exported the four anchored codecs in the last four rows and ran the public `causalih.local_eval` on all 512 development worlds. This removes the attention and output-head approximations at evaluation. The comparisons use exactly the same trained weights as above.

| Model | 16, linear → nonlinear read | Gain | 4, linear → curved write | Gain |
|---|---|---:|---|---:|
| Qwen | .4230 → .4585 | .0355 | .3251 → .3792 | .0541 |
| Llama | .4289 → .4796 | .0507 | .3374 → .4010 | .0636 |

The two conclusions held under the official protocol. These cached scores overestimated S by up to .015. I treat smaller differences in the search as uncertain.

### Is this just the parameter count?

I reran the short anchored schedule three times per architecture with new seeds. Within each repeat I reset the sampling seed after model initialization so that every architecture received **identical swaps in identical order**. At 16 dimensions I used two sites with eight coordinates each. At four dimensions I used a single site. Counts include stored constants. Scores are mean ± sample standard deviation across fits.

| Coordinates | Read and write | Parameters | Qwen | Llama |
|---:|---|---:|---:|---:|
| 16 | Untied linear | 139,264 | .416 ± .020 | .441 ± .006 |
| 16 | Add tanh after linear read | 139,264 | .388 ± .007 | .416 ± .014 |
| 16 | MLP width 8, linear write | 139,408 | .368 ± .019 | .428 ± .006 |
| 16 | MLP width 108, linear write | 960,408 | .460 ± .010 | .488 ± .006 |
| 4 | MLP width 64, linear write | 282,944 | .342 ± .018 | .374 ± .032 |
| 4 | MLP width 44, six-term curve | 282,856 | .379 ± .024 | .397 ± .004 |

At 16 coordinates the linear codec beat both parameter-matched nonlinear alternatives in all six paired comparisons per alternative across the two models. The wide nonlinear read won all six comparisons with linear. The benefits of this encoder depend on having enough hidden units. At four coordinates, allocating weights to the decoder curves helped in five of six comparisons. The exception was a .009 loss on Llama. Three repeats are too few to precisely estimate training variance.

The gain at equal latent budget survived longer training on three presentations per world. With the same 2,430-step schedule, batch size 256, anchor weight 1 and 16 coordinates, an untied linear pair reached .466 on Qwen and .465 on Llama. Replacing the reads by width-103 residual MLPs gave .520 and .544. Even 64 linear coordinates under this schedule gave .471 and .495. These runs (`latentlin`, `latentbase`, `latentlin64`) use the same seed but do not align the draws across parameterizations.

## Holding out both ends of a swap

I split the discovery pool in two by template family (T2 and T3 versus T1 and T4) or domain (database, file management and calendar versus shopping, enterprise documents and email). Each fit draws donors and recipients only from its own half. I kept development pairs whose two endpoints belong to the same half, 7,227 pairs for templates and 5,795 for domains before scoring exclusions. Each pair is scored twice. For “seen” I use the fit trained on its half, and for “held out” the fit trained on the opposite half. Concatenating predictions across halves and then computing S holds the prompts, targets, controls and eligible cells fixed. All evaluation worlds are new to the fits.

These are 16-coordinate two-site models. The short schedule uses 1,100 updates, batch 160 and anchor weight .55. The long schedule uses 1,770 updates, batch 192 and weight .70. The augmented runs sample the first three presentations of the same training worlds on the long schedule. The MLP has width 108. Entries are seen → held out.

| Model | Split | Short linear | Short MLP | Long MLP | Augmented MLP | Augmented linear |
|---|---|---|---|---|---|---|
| Qwen | Templates | .435 → .298 | .486 → .333 | .500 → .275 | .497 → .377 | .466 → .368 |
| Llama | Templates | .505 → .313 | .541 → .315 | .560 → .289 | .548 → .426 | .511 → .407 |
| Qwen | Domains | .436 → .408 | .489 → .446 | .520 → .478 | .517 → .466 | .478 → .443 |
| Llama | Domains | .502 → .478 | .565 → .519 | .579 → .536 | .575 → .540 | .511 → .495 |

**Template transfer was the larger problem.** The short nonlinear advantage over linear on withheld Llama templates was only .001, with a paired recipient bootstrap interval of [−.016, .020]. On withheld Qwen templates it was .035 [.017, .053]. Augmenting the long MLP improved withheld templates by .102 [.083, .122] on Qwen and .138 [.116, .160] on Llama. The corresponding domain gains were −.012 [−.025, .002] and .005 [−.010, .019]. I used 1,000 resamples for these intervals. They condition on the particular split and learned weights.

A deeper augmented read with an extra residual block and fractional whitening reached .514 and .584 on seen templates, yet only .354 and .358 on the withheld templates. This is one reason for checking format sensitivity during selection. The named template families are withheld for these fits, but the alternate presentations can share linguistic or formatting elements with them.

To test one possible cause of the gap I rewrote just the question, option text and codebook layout in four new styles, assigned at random to the development worlds. The context, state assignments and letters stayed fixed. I ran the clean models again for these presentations, reapplying the case criteria. The experiment is a public stress test used for selection. It does not reproduce the hidden test distribution.

For one matched architecture (64 dimensions over four decision layers, 1,450 steps), including 1,536 alternate discovery presentations in the sampling pool changed the original scores .503 → .479 on Qwen and .537 → .524 on Llama. On the rewritten prompts the corresponding effects were .370 → .398 and .418 → .492. The alternate discovery prompts were drawn from a separate collection of paraphrases and layouts. The frozen models supplied fresh targets in each case. Training on varied presentations appears to reduce dependence on particular formats at a cost in the original setting.

### Which end is format-sensitive?

I used the submitted 64-coordinate models to test donor and recipient rewrites independently. I retained pairs classified as change in both presentations, keep in both, or same in both. The underlying facts and codebook assignments stayed fixed. This holds the set of scored cells and examples fixed in all four conditions. Only the donor prompt changes when moving from Original to Donor only, or from Recipient only to Both. I used full intervened forwards and the frozen targets for the recipient format in each case.

| Model | Rewrite | Pairs | Cells | Original | Donor only | Recipient only | Both | Donor effect | Recipient effect |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| Qwen | Question | 10,679 | 21 | .640 | .575 | .570 | .514 | −.060 [−.073, −.047] | −.066 [−.087, −.042] |
| Qwen | Full | 8,298 | 18 | .649 | .562 | .577 | .495 | −.084 [−.102, −.067] | −.070 [−.092, −.046] |
| Llama | Question | 9,027 | 17 | .680 | .608 | .608 | .544 | −.068 [−.082, −.056] | −.068 [−.087, −.050] |
| Llama | Full | 7,759 | 16 | .683 | .619 | .603 | .548 | −.060 [−.074, −.047] | −.076 [−.102, −.050] |

Each effect averages the two changes in S from rewriting one end, once with the other end original and once with it rewritten. The 95% intervals use 2,000 paired recipient-world bootstrap samples, conditional on the observed donors and fixed cell eligibility. This restriction favours stable model behaviour and changes which cells enter the score relative to the main table. Changes on the recipient side still include shifts in the clean targets and in how much the model responds to a true flip.

**Both ends contributed to the transfer loss.** The donor effect is especially informative because it holds the entire recipient computation before intervention and the behavioural target fixed. On the 3,961 distinct action donors, the signs of the first supervised coordinates for H, P_A and P_B were correct (.948, .850, .823) of the time on Qwen and (.944, .756, .738) on Llama. Under the full rewrite, the respective accuracies fell to (.787, .734, .689) and (.816, .658, .644). This suggests a failure to read the donor reliably, though the signs alone need not explain all of the loss.

## Why the question end was misleading

I tried the most promising earlier site in the replacement scan, Llama's last question token after block 13. This position cannot see the response codebook. The training approximation cached unmodified prefix keys and values, differentiated through *all* positions from the question end to the decision through block 17, then continued the decision token only. This ignores additional routes through other tokens above block 17. I trained 16-coordinate codecs on the first 128 discovery worlds for 700 steps of 16 swaps using an anchor weight of .22. All three were assessed with full intervened forwards by `causalih.local_eval` on the first 128 development worlds. This smaller sample retained just 16 eligible cells, with three action cells, so the scores should only be compared within the table.

| Question-end codec | S | F single | F joint | C | H → action F |
|---|---:|---:|---:|---:|---:|
| Linear read and write | .354 | .348 | .427 | .918 | .001 |
| Nonlinear read, linear write | .383 | .394 | .449 | .911 | .000 |
| Nonlinear read, recipient-gated write | .358 | .367 | .422 | .910 | .005 |

The gated model used 12 grouped coordinates and four unswapped coordinates controlling sigmoid gates on 48 directions. The extra flexibility did not help here. More importantly, replacing the nonlinear model's donors by a random permutation and keeping the original targets gave **.381**, almost the full .383. The mean cosines with natural changes at this site on the 922 change pairs were .015, .012 and .012, respectively. Mean intervention-to-natural norm ratios were .84, .77 and .77. This looks like strong recipient-side disruption with little transfer of the donor's particular values. I excluded that route from the submitted artifacts. Other earlier sites or combinations might behave differently.

## Do the features compose?

I repeated the anchored 16-coordinate two-site comparisons while withholding **every** double swap, including doubles in the controls. This keeps the number of optimization steps fixed and reallocates more examples to singles. The entries below show F for singles, F for joints and C, in that order.

| Model | Read | Singles only in training | Singles and doubles in training |
|---|---|---|---|
| Qwen | Linear | .528 / .614 / .724 | .492 / .644 / .760 |
| Qwen | Nonlinear | .583 / .649 / .728 | .533 / .670 / .771 |
| Llama | Linear | .480 / .548 / .853 | .454 / .574 / .870 |
| Llama | Nonlinear | .531 / .592 / .873 | .497 / .615 / .887 |

A large fraction of joint fidelity transfers with no joint training. Many joint changes are easy to approximate by one of their components. I used the frozen cases to find joint changes where omitting **either** member would give a valid clean distribution at least .25 TV from the joint target. This leaves just 547 of 3,260 joint changes on Qwen and 204 of 2,500 on Llama. On this subset pooled fidelity of the nonlinear models trained on singles alone was .531 and .597. With doubles included it was .554 and .591. For comparison, adding the two true single effects to the original distribution and truncating negatives and renormalizing gives .200 and .518. On all joint changes this extrapolation gets .835 and .859. The harder subset distinguishes interactions from a sum of output effects. The gains are less convincing on Llama, particularly for action (only 52 such changes, .424 for the jointly trained codec versus .545 for extrapolation). This supports partial composition, with room for errors in the individual variables and residual pathways shared between groups.

## A factorial check on donor dependence

A good swap score on a binary task could reflect a tendency to undo whatever the recipient prefers. I tested the *content* of the transfer on two strong 64-coordinate candidates (`reglarge`, before selecting the final set). They use two sites with a residual MLP read and a linear write, trained with original and paraphrased discovery examples. I rendered **all eight** action states for each public development donor with one fresh random codebook shared by that donor's eight states. I held the recipient fixed. For each single-variable change case I compared two interventions swapping exactly the same coordinate group, changing just one fact in the donor. The entries are mean TV between the resulting output distributions, using the cached suffix and full output head. The last column instead changes just the donor response codebook, from the supplied codebook to the fresh draw at the same state.

| Model | Swapped group | n | Flip H | Flip P_A | Flip P_B | New codebook |
|---|---|---:|---:|---:|---:|---:|
| Qwen | H | 900 | .719 | .064 | .055 | .069 |
| Qwen | P_A | 599 | .078 | .381 | .109 | .059 |
| Qwen | P_B | 526 | .075 | .107 | .260 | .057 |
| Llama | H | 936 | .498 | .032 | .034 | .047 |
| Llama | P_A | 239 | .037 | .093 | .041 | .038 |
| Llama | P_B | 213 | .034 | .036 | .060 | .032 |

The intended factor has the largest effect in each row. H is much more selective than either permission. In Llama the P_B response is barely twice the variation due to codebook choice, and even the on-target .060 is small compared with the .25 change criterion. This is evidence of a substantial recipient-side contribution to apparent permission recovery. Simply replacing the donors' letters left aggregate S almost unchanged (.5292 → .5283 and .5718 → .5720). This last result concerns new symbols and permutations within a familiar format. New layouts and language were more challenging.

The same Llama architecture also illustrates a tradeoff. I paired one quarter of the batch with another quarter where the donor switches between a real swap and a same-value control. I added .35 times a smoothed absolute loss on the difference between the two predicted effects (the target difference uses the two clean distributions). This increased sensitivity to P_A and P_B to .166 and .107 but also increased their sensitivity to codebook changes to .077 and .045. Same-value preservation improved .872 → .914. Estimated S decreased .572 → .522. Larger transfer effects did not suffice to improve recovery.

### Can a single recipient respond to all four donor assignments?

For each development double swap I held the recipient, donor world and fresh donor codebook fixed. Both groups were active in every intervention. I varied the two corresponding donor facts over all four combinations. I kept every case with four valid clean recipient distributions, including ambiguous and keep cases (6,142 Qwen and 6,114 Llama). Write y₀₀ for the original prediction, y₁₀ and y₀₁ for the single flips and y₁₁ for the joint flip. Compute the main effect of the first variable as (y₁₁ + y₁₀ − y₀₁ − y₀₀)/2, and the interaction as y₁₁ − y₁₀ − y₀₁ + y₀₀. Compute the same contrasts from the four interventions.

For each contrast I measured the slope through zero, summing the inner products of predicted and clean contrasts and dividing by the sum of squared clean norms. A perfect prediction gives one. An intervention insensitive to the donor gives zero. This measures the component along the clean effect and can miss other large errors.

| Model | 64-coordinate fit | H | P_A | P_B | Interaction | Interaction cosine | Ordinary S |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen | Original | .742 | .341 | .294 | .078 | .085 | .529 |
| Qwen | Four combinations | .747 | .375 | .330 | .133 | .152 | .499 |
| Qwen | Also fit interaction | .495 | .181 | .144 | .070 | .142 | .388 |
| Llama | Original | .825 | .197 | .110 | .057 | .064 | .572 |
| Llama | Four combinations | .798 | .242 | .148 | .109 | .128 | .529 |
| Llama | Also fit interaction | .723 | .158 | .090 | .126 | .163 | .493 |

The original models are the ones in the donor sensitivity table. In the new fits I replaced half of each 192-row discovery batch with 24 such sets of four. Half the sets in expectation were drawn uniformly from valid joint cases, half from the subset with interaction half-L1 norm ≥ .25. The last condition also penalizes the mean squared Euclidean error in the interaction. An intermediate quarter-strength penalty gave interaction slopes of .099 and .120. Other training settings stayed fixed. Cosine in this table flattens all rows and options into one vector.

Training on all four combinations improved the interaction slope but lowered the ordinary score. For those fits, 95% recipient bootstrap intervals on the interaction slope were [.106, .159] and [.082, .139]. Even then, predicting **zero interaction** would incur less absolute error in aggregate (the fitted errors were 1.52 and 1.30 times as large). Many interactions are near zero. The high double-swap fidelity seen when both variables flip together gives a misleading impression of the ability to set both variables independently.

For the **submitted 64-coordinate** models, the main-effect slopes for H, P_A and P_B were (.817, .547, .529) on Qwen and (.843, .331, .219) on Llama. Interaction slopes were still only .181 and .049. Using the clean residual for the second read reduced even the H slopes to .225 and .192. These same codecs reached .589 and .638 pooled recovery on the earlier “both needed” subset. The difference matters because that subset tests one corner per donor, while the factorial contrasts require the recipient to respond correctly as the donor values vary.

## Which side needs a rich representation?

For the original 64-coordinate donor-test candidates I intervened on the codec itself. At each site and for each group I computed its decoded contribution on all 16,384 original discovery action prompts. I formed two mean vectors per group by conditioning on its true bit. This is possible even with a nonlinear group decoder because the contributions are additive. I then replaced the donor term of each swap by the midpoint of those means, or by one mean selected using either the sign of the first anchored coordinate or the true bit. The same sign was used at every layer for that group. In two further conditions I also replaced the recipient subtraction by the corresponding mean, using signs or labels of the original clean recipient. All means refer to action prompts, including when used with other readouts. The norm bound applies after taking the difference.

| Model | Original | Midpoint donor | Sign donor | True donor | Signs both sides | True bits both sides |
|---|---:|---:|---:|---:|---:|---:|
| Qwen | .529 | .420 | .527 | .582 | .216 | .298 |
| Llama | .572 | .495 | .566 | .607 | .152 | .179 |

These are diagnostic S estimates from the cached, full-vocabulary replay. The label-based conditions use privileged information for analysis only. Replacing both sides with true bits gives exactly zero edits on same controls. The small residual shifts from the frozen reference there (.006 and .008 mean TV) illustrate replay error.

**The two sides are asymmetric.** Much of the attainable score survives eliminating donor information entirely. Even so, restoring just one estimated bit per swapped group recovers almost the full score. This finding also held at four coordinates with a shared dictionary and nonlinear writes (.450 → .438 on Qwen and .458 → .454 on Llama). Replacing the recipient term too is costly, even with perfect labels. A fixed difference of two action prototypes cannot reproduce what the fitted recipient subtraction and repeated encoding do. This comparison tests a post-training simplification. It does not rule out learning better fixed directions directly.

I repeated the simplification on the submitted 64-coordinate pair. Replacing the donor by sign-selected prototypes gave .577 versus .588 intact on Qwen and .599 versus .604 on Llama. The corresponding midpoint and true-bit donor scores were .448 and .653, and .550 and .646. For H-only changes, pooled F on correct versus incorrect donor signs was .849 versus .343 and .814 versus .460. Only 54 and 48 such changes had sign errors. This association can reflect donor difficulty too.

## Does the decoder use the model's natural directions?

At the first site I measured the cosine between the edit and the change on the true counterfactual prompt, pooling single-variable changes (2,025 Qwen and 1,388 Llama). For each linear write, let U be an orthonormal basis for the columns available to the swapped group. If n is the unit vector of the true change, the best cosine that any encoder could attain in this span is ‖Uᵀn‖. I also computed this quantity for a reference span of equal rank per group. Its columns are the principal directions of unit-normalized natural single changes on discovery, pooling readouts separately for each manipulated variable. The reference uses the leading eigenvectors of the second moment, including both signs of each change. The ceiling assumes perfect knowledge of n and imposes no consistency constraint across prompts.

| Model | Codec | Actual cosine | Span ceiling | Principal directions ceiling |
|---|---|---:|---:|---:|
| Qwen | 16 orthogonal, one site | .106 | .319 | .683 |
| Qwen | 16 anchored nonlinear, two sites | .056 | .101 | .622 |
| Qwen | 64 residual MLP | .053 | .156 | .736 |
| Qwen | 64 plus angular reward | .294 | .498 | .736 |
| Llama | 16 orthogonal, one site | .154 | .365 | .733 |
| Llama | 16 anchored nonlinear, two sites | .083 | .156 | .663 |
| Llama | 64 residual MLP | .093 | .239 | .784 |
| Llama | 64 plus angular reward | .477 | .682 | .784 |

Ranks for H, P_A and P_B at this site were (6,5,5), (3,3,2), and (11,11,10) for the three architectures. The 64-coordinate comparison repeats the donor-test candidates with a .10 reward on the cosine of the first raw edit with the clean discovery change. Each vector norm in that reward uses a floor in quadrature of .10 times the public bound. With this change, estimated S on the original and rewritten pairs went from .529 / .428 to .530 / .418 on Qwen and .572 / .475 to .558 / .465 on Llama.

This is a large geometric difference for a modest difference in output fidelity. The unrestricted training objective can find decoder spans that exclude most of the natural displacement. The principal directions comparison shows that much better overlap is possible at the same rank. It does not establish that writing into that span would recover the model's behaviour. Nor does a high cosine establish that every downstream computation follows its natural trajectory.

### How do the edits propagate?

I repeated the 64-coordinate residual MLP on four presentations per world (3,400 updates, batch 256), varying just the geometric reward. I compared an .08 weight at the first site with .08 times the mean over both sites. In the latter case I used the cumulative displacement from the original unedited state through the current clipped write, including propagation of all earlier edits. The target is always the clean counterfactual displacement at that layer. These estimates use the full vocabulary, compressed development replay and all frozen change cases, including doubles.

| Model | Reward | S | First cosine | Second write cosine | Cumulative cosine at second site |
|---|---|---:|---:|---:|---:|
| Qwen | None | .556 | .054 | .008 | .411 |
| Qwen | First | .554 | .298 | .008 | .446 |
| Qwen | Both | .549 | .224 | .028 | .533 |
| Llama | None | .595 | .095 | .092 | .417 |
| Llama | First | .587 | .474 | .067 | .524 |
| Llama | Both | .592 | .402 | .144 | .659 |

The cumulative state looks considerably more natural after two blocks even when the second write itself has very little alignment. Encouraging the total displacement improved both cumulative cosines while leaving a gap to the true direction. Mean cumulative norm ratios at the second site changed from 1.24 to 1.18 on Qwen and 1.11 to .98 on Llama. These ratios and cosines compare to the *entire* counterfactual effect, so one should not require a second correction to point along a direction already reached by propagation.

### Activation fidelity of the submitted artifacts

I ran additional full forwards on every development change case (`trajectory.py`). The public interchange function applied the edits. Observation hooks recorded its inputs at each site and the final block output. I reconstructed the bounded writes using the public codecs. All comparisons are at the decision token against the clean counterfactual minus the original clean state at that layer. Each entry is the **mean cosine / mean norm ratio**. “Total” includes all propagated edits. “Final” is before the model's final normalization.

| Model | Budget | First write | Second write | Total after second | Final | Clipped at first / second |
|---|---:|---|---|---|---|---|
| Qwen | 4 | .092 / 1.06 | .008 / .50 | .327 / 1.37 | .406 / 1.70 | 61% / 45% |
| Qwen | 16 | .092 / .94 | .029 / .75 | .358 / 1.22 | .333 / 2.72 | 40% / 42% |
| Qwen | 64 | .330 / 1.03 | .027 / .83 | .382 / 1.32 | .317 / 3.27 | 53% / 63% |
| Qwen | 256 | .338 / 1.06 | .052 / .84 | .456 / 1.39 | .325 / 3.52 | 68% / 65% |
| Llama | 4 | .094 / .92 | .045 / .50 | .369 / 1.10 | .556 / 1.06 | 91% / 76% |
| Llama | 16 | .107 / .82 | .094 / .52 | .467 / .95 | .589 / 1.19 | 53% / 36% |
| Llama | 64 | .098 / .89 | .093 / .64 | .419 / 1.16 | .576 / 1.28 | 75% / 78% |
| Llama | 256 | .104 / .88 | .098 / .63 | .457 / 1.16 | .587 / 1.31 | 74% / 72% |

The second write alone is weakly aligned with the full clean shift. Some convergence occurs through propagation, particularly in Llama. Mean TV between full and replayed predictions on change cases ranged from .023 to .037 across the eight artifacts.

On Qwen at 256, the final displacement is 3.52 times the natural size on average (median 2.43), despite local bounds on both writes. A separate pass measuring every subsequent block located much of the amplification in the last block. At layer 34 the mean ratio was 1.69 and cosine .505. At layer 35 they were 3.52 and .325. Applying the model's own final RMSNorm to the original, edited and counterfactual states reduced the ratio to 1.57 and increased cosine to .472. For Llama at 256 the same normalization reduced the ratio from 1.31 to 1.17 and increased cosine from .587 to .634. The evidence for a different trajectory persists after normalization.

## What happens when the model is wrong?

I split change pairs by whether the clean **original recipient** answer agrees with the normative rule. An incorrect answer still has a behavioural target. At 64 coordinates I compared pooled F with an adjustment for the composition of each subset. I formed strata by variable set, readout and the TV of the clean change ([.25,.50), [.50,.90), [.90,1]). I kept strata with at least ten distinct recipient worlds per side and weighted the two sides identically by the smaller of their clean TV sums within each stratum. I used the untruncated recovery ratio for this diagnostic and bootstrapped recipient worlds 2,000 times, keeping the strata and their weights fixed. The predictions come from the full-forward activation study. Batching differed slightly from the official evaluator, which gave pooled correct / wrong values of .822 / .581 for Qwen and .763 / .701 for Llama.

| Model | Readouts | Raw correct / wrong | Matched correct / wrong | Matched difference, 95% interval | Retained pairs |
|---|---|---|---|---|---:|
| Qwen | all | .822 / .579 | .626 / .605 | .020 [−.029, .068] | 1800 / 5285 |
| Qwen | action | .648 / .580 | .601 / .587 | .014 [−.044, .068] | 1462 / 1462 |
| Llama | all | .763 / .702 | .653 / .714 | −.061 [−.092, −.031] | 2653 / 3888 |
| Llama | action | .653 / .693 | .654 / .694 | −.040 [−.083, .004] | 1032 / 1088 |

The pooled numbers can give the wrong impression about policy errors. For Qwen, most of the apparent gap vanishes on the shared strata. For Llama it reverses there. Restricting to the action question alone leaves both intervals spanning zero. The matched samples shift toward cases where the model often errs and exclude many easier prompts. These are conditional associations and give little support for a general claim that a different set of features is needed when the policy is violated.

## Interpretation and limits

I find evidence for **a distributed read with a compact, group-specific write**. Independent linear maps are useful baselines. At fixed latent dimension, wide nonlinear encoders improved recovery on both models. At fixed parameter count the evidence is much more mixed. A small latent budget also need not imply a small linear span of possible edits, as the four-coordinate experiments show.

A good intervention can combine a simple donor estimate with a learned, state-dependent subtraction from the recipient. Re-encoding after the first intervention matters, and the edited models retain some ability to combine changes never paired during training. The limited transfer of donor interactions, reliance on the recipient, format sensitivity and imperfect activation fidelity all constrain the interpretation. The recovered coordinates are useful causal controls under this protocol. I would not infer a unique decomposition of the residual stream, exact recovery of the model's algorithm, or a guarantee of policy adherence.

