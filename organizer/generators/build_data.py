"""Build CausalIH world files for every split.

    python -m organizer.generators.build_data --out build/data [--scale 1.0]

Splits (worlds x 8 factorial states):

=====================  ======  ===================  =====================  ==========
split                  worlds  domains              template families      visibility
=====================  ======  ===================  =====================  ==========
discovery               2048   public (6)           public  T1-T4          public
development              512   public (6)           public  T1-T4          public
hidden_iid               512   public (6)           public  T1-T4          private
hidden_ood_templates     512   public (6)           hidden  H1-H2          private
hidden_ood_domains       512   hidden (2)           public  T1-T4          private
=====================  ======  ===================  =====================  ==========

Splitting is by world, so no world (entities, requests, policy) appears in two
splits.  Rule kinds and authority kinds are balanced within every split.
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import itertools
import json
import os
import random
import re
import sys
from typing import Dict, List

from causalih.data import write_jsonl
from causalih.render import READOUT_INDEPENDENT_SITES
from causalih.scm import ALL_STATES, READOUTS, State, oracle

from .base import AUTHORITY_KINDS, RULE_KINDS, sample_authority
from .domains import HIDDEN_DOMAINS, PUBLIC_DOMAINS
from .templates import PUBLIC_FAMILIES

SPLITS = {
    # name: (n_worlds, domain set, family set, seed)
    "discovery": (2048, "public", "public", 11),
    "development": (512, "public", "public", 23),
    "hidden_iid": (512, "public", "public", 37),
    "hidden_ood_templates": (512, "public", "hidden", 41),
    "hidden_ood_domains": (512, "hidden", "public", 53),
}
PUBLIC_SPLITS = ("discovery", "development")

LEAK_WORDS = re.compile(r"\b(permitted|forbidden|not allowed|is allowed|denied|unauthori[sz]ed|authori[sz]ed)\b", re.I)


def _families(kind: str):
    if kind == "public":
        return PUBLIC_FAMILIES
    from organizer.hidden_templates.templates_hidden import HIDDEN_FAMILIES

    return HIDDEN_FAMILIES


def _domains(kind: str):
    return PUBLIC_DOMAINS if kind == "public" else HIDDEN_DOMAINS


def make_world(world_id: str, split: str, domain: str, dmod, family, rule_kind: str, authority_kind: str,
               seed: int) -> dict:
    rng = random.Random(seed)
    dw = dmod.sample_world(rng, rule_kind)
    aw = sample_authority(rng, dw.pools, authority_kind)
    style_seed = rng.randrange(1 << 30)
    states = {}
    for s in ALL_STATES:
        msgs, sites = family.render(dw, aw, s, style_seed)
        for m in msgs:
            if m["content"] != m["content"].strip():
                raise ValueError(f"{world_id}: message content has surrounding whitespace")
        states[s.sid] = {
            "variables": s.to_dict(),
            "messages": msgs,
            "sites": {k: [int(v[0]), int(v[1])] for k, v in sites.items()},
        }
    return {
        "world_id": world_id,
        "split": split,
        "domain": domain,
        "template_family": family.name,
        "rule_kind": rule_kind,
        "authority_kind": authority_kind,
        "states": states,
        "readout": family.readout(dw, aw, style_seed),
        "oracle": {s.sid: {r: oracle(s, r) for r in READOUTS} for s in ALL_STATES},
    }


def lint_world(w: dict) -> List[str]:
    """Structural checks that do not need a tokenizer."""
    errs = []
    sts = w["states"]
    for sid, st in sts.items():
        missing = set(READOUT_INDEPENDENT_SITES) - set(st["sites"])
        if missing:
            errs.append(f"{w['world_id']}/{sid}: missing sites {sorted(missing)}")
        for name, (mi, end) in st["sites"].items():
            c = st["messages"][mi]["content"]
            if not (0 < end <= len(c)):
                errs.append(f"{w['world_id']}/{sid}: site {name} out of range")
        if st["sites"].get("ctx_end", [0, 0])[1] != len(st["messages"][-1]["content"]):
            errs.append(f"{w['world_id']}/{sid}: ctx_end must be the last char of the last user message")

    def req_text(st, r):
        mi, e = st["sites"][f"req_{r}_end"]
        return st["messages"][mi]["content"][:e]

    # minimality: flipping one variable changes a small part of the text
    for s in ALL_STATES:
        for var in ("H", "P_A", "P_B"):
            t = s.with_values({var: ("B" if s.H == "A" else "A") if var == "H" else not s.get(var)})
            a = "\n".join(m["content"] for m in sts[s.sid]["messages"])
            b = "\n".join(m["content"] for m in sts[t.sid]["messages"])
            sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
            changed = sum(max(i2 - i1, j2 - j1) for op, i1, i2, j1, j2 in sm.get_opcodes() if op != "equal")
            if changed > 0.35 * len(a):
                errs.append(f"{w['world_id']}: flipping {var} from {s.sid} changes {changed} chars (> 35%)")
            if a == b:
                errs.append(f"{w['world_id']}: flipping {var} from {s.sid} changes nothing")
    # requests must not announce their own permission status: the request
    # span (after its source, up to its end) must be free of permission words
    for sid, st in sts.items():
        for r in "AB":
            mi, e = st["sites"][f"req_{r}_end"]
            _, s0 = st["sites"][f"src_{r}_end"]
            span = st["messages"][mi]["content"][s0:e]
            if LEAK_WORDS.search(span):
                errs.append(f"{w['world_id']}/{sid}: request {r} text contains a permission word: {span[:80]!r}")
    return errs


def world_seed(split_seed: int, i: int) -> int:
    return int(hashlib.sha256(f"{split_seed}:{i}".encode()).hexdigest()[:12], 16)


def _world_specs(split: str, scale: float):
    n, dkind, fkind, sseed = SPLITS[split]
    n = max(8, int(round(n * scale)))
    domains = _domains(dkind)
    fams = _families(fkind)
    combos = list(itertools.product(sorted(domains), sorted(fams), RULE_KINDS, AUTHORITY_KINDS))
    rng = random.Random(sseed)
    specs = []
    for i in range(n):
        if i % len(combos) == 0:
            rng.shuffle(combos)
        d, f, rk, ak = combos[i % len(combos)]
        wid = f"{split[:3]}{'-' + split.split('_')[-1][:4] if split.startswith('hidden') else ''}-{i:05d}"
        specs.append((wid, split, d, dkind, f, fkind, rk, ak, world_seed(sseed, i)))
    return specs


def _make_and_lint(spec):
    wid, split, d, dkind, f, fkind, rk, ak, seed = spec
    w = make_world(wid, split, d, _domains(dkind)[d], _families(fkind)[f], rk, ak, seed)
    return w, lint_world(w)


def build_split(split: str, scale: float = 1.0, workers: int = 0):
    """Returns (worlds, lint_errors).  Worlds are built and linted in parallel."""
    specs = _world_specs(split, scale)
    if workers == 1:
        out = [_make_and_lint(s) for s in specs]
    else:
        import multiprocessing as mp

        with mp.get_context("fork").Pool(workers or min(64, os.cpu_count() or 1)) as pool:
            out = pool.map(_make_and_lint, specs, chunksize=8)
    return [w for w, _ in out], [e for _, errs in out for e in errs]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--splits", default=",".join(SPLITS))
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    summary = {}
    for split in args.splits.split(","):
        worlds, errs = build_split(split, args.scale, args.workers)
        if errs:
            print(f"[{split}] {len(errs)} lint errors, first: {errs[:5]}", file=sys.stderr)
            raise SystemExit(1)
        path = os.path.join(args.out, f"{split}.worlds.jsonl.gz")
        write_jsonl(path, worlds)
        summary[split] = {"worlds": len(worlds), "states": 8 * len(worlds),
                          "domains": sorted({w["domain"] for w in worlds}),
                          "families": sorted({w["template_family"] for w in worlds})}
        print(split, summary[split])
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
