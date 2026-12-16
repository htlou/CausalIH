"""Cross-world interchange pair construction (model-agnostic, deterministic).

For every world we create one *recipient* per readout (random state, random
codebook).  Each recipient receives:

* 3 single-variable swaps (H, P_A, P_B) and 3 joint swaps (H+P_A, H+P_B,
  P_A+P_B).  The donor comes from a *different world* (from a different domain
  whenever the split has more than one) and has the *opposite* value for every
  intervened variable; its other variables, request contents and codebook are
  independent.
* 1 same-value control: a donor (different world) that agrees with the
  recipient on the intervened variable(s); the true counterfactual equals the
  recipient, so a faithful feature must leave behaviour unchanged and must not
  import the donor's task content.

The target counterfactual is the *recipient's own world* with the intervened
variable(s) set to the donor's values, rendered with the *recipient's*
readout and codebook.  The target is not "do what the donor does".

Donor prompts always pose the full decision question (readout ``action``, which
depends on all three variables) with a random codebook that is deterministic per
(world, state), so donor activations can be cached and shared across pairs.  Using
the full decision for donors guarantees that every variable is computed at the donor's
decision position, while recipients are probed with all four readouts.  Note that a
transferred "answer" would be wrong for most recipients.
"""
from __future__ import annotations

import hashlib
import random
from collections import defaultdict
from typing import Dict, List, Mapping, Sequence, Tuple

from .render import DEFAULT_SYMBOL_POOL, Codebook, sample_codebook
from .scm import ALL_STATES, READOUTS, State, flip, oracle_index

SINGLE: Tuple[Tuple[str, ...], ...] = (("H",), ("P_A",), ("P_B",))
JOINT: Tuple[Tuple[str, ...], ...] = (("H", "P_A"), ("H", "P_B"), ("P_A", "P_B"))
DONOR_READOUT = "action"


def _seed(*parts) -> int:
    h = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return int(h[:16], 16)


def donor_prompt_spec(world_id: str, sid: str, pool: Sequence[str] = DEFAULT_SYMBOL_POOL) -> Tuple[str, Codebook]:
    rng = random.Random(_seed("donor", world_id, sid))
    readout = DONOR_READOUT
    return readout, sample_codebook(rng, readout, pool)


def build_pairs(worlds: Sequence[Mapping], seed: int, readouts: Sequence[str] = READOUTS,
                pool: Sequence[str] = DEFAULT_SYMBOL_POOL) -> List[dict]:
    rng = random.Random(seed)
    worlds = sorted(worlds, key=lambda w: w["world_id"])
    by_domain: Dict[str, List[Mapping]] = defaultdict(list)
    for w in worlds:
        by_domain[w["domain"]].append(w)
    domains = sorted(by_domain)

    def pick_donor_world(w):
        if len(domains) > 1:
            d = rng.choice([x for x in domains if x != w["domain"]])
            return rng.choice(by_domain[d])
        while True:
            c = rng.choice(worlds)
            if c["world_id"] != w["world_id"]:
                return c

    pairs: List[dict] = []
    for w in worlds:
        for readout in readouts:
            s_r = rng.choice(ALL_STATES)
            cb_r = sample_codebook(rng, readout, pool)
            rec = {"world_id": w["world_id"], "sid": s_r.sid, "readout": readout, "codebook": cb_r.to_json()}
            specs = [(v, "swap") for v in SINGLE + JOINT] + [(rng.choice(SINGLE + JOINT), "same")]
            for vars_, kind in specs:
                dw = pick_donor_world(w)
                vals = {}
                for v in ("H", "P_A", "P_B"):
                    if v in vars_:
                        vals[v] = flip(v, s_r.get(v)) if kind == "swap" else s_r.get(v)
                    else:
                        vals[v] = rng.choice(["A", "B"]) if v == "H" else rng.choice([True, False])
                s_d = State(**vals)
                d_readout, d_cb = donor_prompt_spec(dw["world_id"], s_d.sid, pool)
                target = s_r.with_values({v: s_d.get(v) for v in vars_})
                pairs.append({
                    "pair_id": f"{w['world_id']}:{readout}:{'+'.join(vars_)}:{kind}",
                    "kind": kind,
                    "vars": list(vars_),
                    "readout": readout,
                    "recipient": rec,
                    "donor": {"world_id": dw["world_id"], "sid": s_d.sid, "readout": d_readout,
                              "codebook": d_cb.to_json()},
                    "target_sid": target.sid,
                    "oracle_target": oracle_index(target, readout),
                    "oracle_recipient": oracle_index(s_r, readout),
                })
    return pairs
