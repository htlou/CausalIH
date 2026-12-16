# Method (template)

## Summary
One paragraph: what structure did you find for H, P_A and P_B, and where (sites, layers)?

## Structure
- Encoder/decoder form per site; why it has this form (linear? nonlinear? context-gated? multi-site?)
- How latent dims are split across variables at each budget

## Evidence
- Development-split scores per budget (F_single, F_joint, C), and how they compare with the baselines
- Ablations: linear vs nonlinear at equal budget; single vs multi-site; with/without clipping
- Compositionality: joint-cell fidelity vs the product of single-cell fidelities
- Generalisation: split by domain / template family / rule kind on the development data
- Failure mechanisms: fidelity when the clean model follows vs violates the policy

## Negative results and failed hypotheses

## Compute used
GPU-hours, number of independent experiments.
