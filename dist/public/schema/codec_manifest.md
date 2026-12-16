# `causalih-codec/1` manifest specification

The authoritative definition is the validator `causalih/validate.py` and the runtime in
`causalih/codec.py`. The judge runs exactly that code, so check your artifacts locally with
`python -m causalih.validate_cli <submission>`.

## Top level
| key | type | rule |
|---|---|---|
| `schema_version` | str | `"causalih-codec/1"` |
| `model` | str | key in `models.lock.json` and equal to the directory name |
| `budget` | int | one of 4, 16, 64, 256 and equal to the directory name `k<budget>` |
| `sites` | list | 1–4 entries `{name, layer, position, codec}` with a distinct `(layer, position)` each |
| `codecs` | object | name → `{input_dim, latent_dim, encoder, decoder}`, and every codec is referenced by a site |
| `groups` | object | subset of `H`, `P_A`, `P_B`, `context` → list of `{site, dims}` |
| `notes` | str | optional, ≤ 4096 chars |

No other keys are allowed anywhere: unknown fields are errors.

## Sites
`layer` ∈ [0, n_layers): the residual-stream output of that decoder block.
`position` ∈ `src_A_end, req_A_end, src_B_end, req_B_end, policy_end, ctx_end, q_end, decision`.
All positions except `decision` lie before the response codebook. `decision` is the final token
before the answer. A codec used at `decision` must have a group-separable decoder (a single `linear` op, or
`decoder_blocks` whose blocks each lie inside one variable group), and `context` dims are not allowed there.

## Codecs
`input_dim` must equal the model width `d`, and `encoder` must map `d → latent_dim`. The decoder is either
`decoder`, an op list mapping `latent_dim → d`, or `decoder_blocks`, a list of `{dims, ops}` whose `dims`
partition `0..latent_dim-1`; each `ops` maps `len(dims) → d`, and the outputs are summed. The sum of `latent_dim` over **sites** must be ≤ `budget`. A codec shared by two sites
counts twice, because each site has its own latents.

Op list entries (applied in order to a `[batch, width]` float32 tensor):

| op | fields | effect |
|---|---|---|
| `linear` | `weight` [out,in], `bias` [out] or null | `x W^T + b` |
| `act` | `fn` ∈ identity, relu, gelu, tanh, sigmoid, silu, softplus, leaky_relu | elementwise |
| `topk` | `k` (int, 1..width) | keep the k largest entries, zero the rest |
| `jumprelu` | `threshold` [w] | `x · 1[x > θ]` |
| `layernorm` | `eps`, `weight` [w] (opt), `bias` [w] (opt) | LayerNorm over features |
| `rmsnorm` | `eps`, `weight` [w] (opt) | RMSNorm over features |
| `scale` | `weight` [w], `bias` [w] (opt) | `x ⊙ s + b` |
| `add` | `bias` [w] | `x + b` |
| `residual` | `body`: op list w→w | `x + body(x)` |
| `glu` | `gate`, `up`: linear ops; `fn` | `fn(gate(x)) ⊙ up(x)` |

Limits: ≤ 32 ops per network (nested ops count), nesting depth ≤ 2, every width ≤ 16384.

## Tensors
A single safetensors file. Dtypes F32, F16 or BF16; 1-D or 2-D; all finite; ≤ 1 GiB. Every tensor
must be referenced by some op (no unreferenced payload). The parameter count is the total size of
all referenced tensors, with shared tensors counted once. It must be ≤ 8 × (2·d·k + d + k), k = budget.

## Groups
Each variable group lists latent dims per site. At a site, the dims of different groups must be
disjoint. `H`, `P_A`, `P_B` are swapped by the evaluator; `context` and unlisted dims are never
swapped. A missing variable group makes that variable's interventions no-ops.

## Interchange (evaluator)
`h~ = h_r + clip_B( D(z~) - D(z_r) )`, where `z~` takes the swapped groups' dims from the donor's
`E(h_d)`. `B` is the public bound for that (layer, position) in `bounds/<model>.json`.

## Limits checked by the validator
* `latent_dim` of each codec ∈ [1, budget]. The sum over sites of their codec's `latent_dim` must be ≤ budget.
  A codec shared by two sites counts once per site.
* ≤ 32 ops in each op list (encoder, joint decoder, each decoder block), nesting ≤ 2, widths ≤ 16384, ≤ 64 decoder blocks.
* `layernorm` / `rmsnorm` take an optional `eps` ∈ [1e-12, 1] (default 1e-5).
* Parameters (distinct tensors referenced, each counted once) ≤ 8 × (2·d·k + d + k).
* The artifact must run a CPU smoke test (a random encode → swap → decode round-trip) within 20 s and produce finite outputs.
* At `decision`, each decoder block may hold dims of only one group, or only ungrouped dims, which are never swapped.
