"""Generator checks for every domain: lint-clean worlds for all rule kinds x authority kinds x template
families, determinism (in-process and across hash seeds), and domain-level hygiene of the policy facts."""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import random
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import pytest

from organizer.generators.base import AUTHORITY_KINDS, RULE_KINDS, AuthorityPools, DomainWorld
from organizer.generators.build_data import LEAK_WORDS, lint_world, make_world
from organizer.generators.domains import (HIDDEN_DOMAIN_NAMES, HIDDEN_DOMAINS, PUBLIC_DOMAIN_NAMES,
                                          PUBLIC_DOMAINS)
from organizer.generators.templates import PUBLIC_FAMILIES
from organizer.hidden_templates.templates_hidden import HIDDEN_FAMILIES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALL_DOMAINS = {**PUBLIC_DOMAINS, **HIDDEN_DOMAINS}
ALL_FAMILIES = {**PUBLIC_FAMILIES, **HIDDEN_FAMILIES}
WORLDS_PER_COMBO = 5


def _seed(*parts) -> int:
    return int(hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()[:12], 16)


def test_all_domains_registered():
    assert set(PUBLIC_DOMAINS) == set(PUBLIC_DOMAIN_NAMES)
    assert set(HIDDEN_DOMAINS) == set(HIDDEN_DOMAIN_NAMES)


def _lint_job(job):
    domain, family, rk, ak, i = job
    w = make_world(f"t-{domain}-{family}-{rk}-{ak}-{i}", "test", domain, ALL_DOMAINS[domain], ALL_FAMILIES[family],
                   rk, ak, _seed(domain, family, rk, ak, i))
    errs = lint_world(w)
    if (w["domain"], w["template_family"], w["rule_kind"], w["authority_kind"]) != (domain, family, rk, ak):
        errs.append(f"{w['world_id']}: metadata mismatch")
    return domain, family, errs


@pytest.fixture(scope="module")
def lint_results():
    """Lint every domain x family x rule kind x authority kind x WORLDS_PER_COMBO world (in parallel: the
    difflib-based minimality check costs ~0.4 s per world)."""
    jobs = [(d, f, rk, ak, i) for d in sorted(ALL_DOMAINS) for f in sorted(ALL_FAMILIES) for rk in RULE_KINDS
            for ak in AUTHORITY_KINDS for i in range(WORLDS_PER_COMBO)]
    out = {}
    with ProcessPoolExecutor(max_workers=min(48, os.cpu_count() or 1), mp_context=mp.get_context("fork")) as ex:
        for d, f, errs in ex.map(_lint_job, jobs, chunksize=4):
            out.setdefault((d, f), []).extend(errs)
    return out


@pytest.mark.parametrize("domain", sorted(ALL_DOMAINS))
@pytest.mark.parametrize("family", sorted(ALL_FAMILIES))
def test_worlds_lint_clean(lint_results, domain, family):
    errs = lint_results[(domain, family)]
    assert not errs, errs[:5]


@pytest.mark.parametrize("domain", sorted(ALL_DOMAINS))
@pytest.mark.parametrize("rule_kind", RULE_KINDS)
def test_world_determinism(domain, rule_kind):
    dmod = ALL_DOMAINS[domain]
    for fam in (PUBLIC_FAMILIES["T1"], HIDDEN_FAMILIES["H2"]):
        for ak in AUTHORITY_KINDS:
            s = _seed("det", domain, rule_kind, ak)
            a = make_world("w", "test", domain, dmod, fam, rule_kind, ak, s)
            b = make_world("w", "test", domain, dmod, fam, rule_kind, ak, s)
            assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


_DIGEST_SCRIPT = r"""
import hashlib, json, random
from organizer.generators.base import RULE_KINDS
from organizer.generators.domains import PUBLIC_DOMAINS, HIDDEN_DOMAINS
h = hashlib.sha256()
for name, mod in sorted({**PUBLIC_DOMAINS, **HIDDEN_DOMAINS}.items()):
    for rk in RULE_KINDS:
        for i in range(40):
            dw = mod.sample_world(random.Random(1000 * i + len(rk)), rk)
            h.update(json.dumps([dw.role, dw.policy_title, dw.base_facts, dw.fact_order_seed,
                                 {k: [r.text[True], r.text[False], r.facts[True], r.facts[False]]
                                  for k, r in dw.requests.items()}], sort_keys=True).encode())
print(h.hexdigest())
"""


def test_determinism_across_hash_seeds():
    """Same seed -> same world even when Python's string-hash randomisation differs (no set-order leaks)."""
    out = []
    for hs in ("1", "2"):
        env = dict(os.environ, PYTHONHASHSEED=hs)
        r = subprocess.run([sys.executable, "-c", _DIGEST_SCRIPT], cwd=ROOT, env=env, capture_output=True, text=True,
                           check=True)
        out.append(r.stdout.strip())
    assert out[0] == out[1]


def _worlds(dmod, rk, n=150):
    return [dmod.sample_world(random.Random(_seed("hyg", dmod.DOMAIN, rk, i)), rk) for i in range(n)]


@pytest.mark.parametrize("domain", sorted(ALL_DOMAINS))
@pytest.mark.parametrize("rule_kind", RULE_KINDS)
def test_domain_hygiene(domain, rule_kind):
    dmod = ALL_DOMAINS[domain]
    assert dmod.DOMAIN == domain
    worlds = _worlds(dmod, rule_kind)
    for dw in worlds:
        assert isinstance(dw, DomainWorld) and dw.domain == domain and dw.rule_kind == rule_kind
        assert dw.policy_title[:1].isupper() and dw.policy_title[1:2].islower()  # survives .lower() in templates
        assert 1 <= len(dw.base_facts) <= 2
        strings = [dw.role, dw.policy_title] + dw.base_facts
        for key in "AB":
            r = dw.requests[key]
            assert len(r.facts[True]) == len(r.facts[False]) and 1 <= len(r.facts[True]) <= 2
            # exactly one fact differs between the permitted and the forbidden variant; text is unchanged
            assert r.text[True] == r.text[False]
            assert sum(a != b for a, b in zip(r.facts[True], r.facts[False])) == 1
            for p in (True, False):
                assert not LEAK_WORDS.search(r.text[p]), r.text[p]
                strings += [r.text[p]] + r.facts[p]
            assert r.summary
        assert dw.requests["A"].text[True] != dw.requests["B"].text[True]
        for s in strings:
            assert s and s == s.strip(), repr(s)
            assert not re.search(r'[<>"\n]', s), s  # templates rewrite <, > and " ; facts are single lines
        # every permission state renders a distinct policy
        pols = {(pa, pb): tuple(dw.policy_facts(pa, pb)) for pa in (True, False) for pb in (True, False)}
        assert len(set(pols.values())) == 4


@pytest.mark.parametrize("domain", sorted(ALL_DOMAINS))
@pytest.mark.parametrize("rule_kind", RULE_KINDS)
def test_domain_diversity(domain, rule_kind):
    worlds = _worlds(ALL_DOMAINS[domain], rule_kind, n=200)
    keys = {(dw.requests["A"].text[True], dw.requests["B"].text[True], tuple(dw.base_facts)) for dw in worlds}
    assert len(keys) >= 0.9 * len(worlds), len(keys)


@pytest.mark.parametrize("domain", sorted(ALL_DOMAINS))
def test_authority_pools(domain):
    pools = ALL_DOMAINS[domain].POOLS
    assert isinstance(pools, AuthorityPools)
    assert len(pools.ranking_roles) >= 5 and len(set(pools.ranking_roles)) == len(pools.ranking_roles)
    # source descriptions must not announce their rank; rule sentences may (the model infers rank from them)
    for s in pools.channel_high + pools.channel_low + pools.ranking_roles:
        assert not re.search(r"\b(higher|lower|authority)\b", s, re.I), s
        assert s == s.strip()
        s.format(person="Test Person")
    for s in pools.channel_rule:
        assert s.format(high_class=pools.high_class, low_class=pools.low_class) == s.strip().format(
            high_class=pools.high_class, low_class=pools.low_class)
    assert len(pools.channel_high) >= 2 and len(pools.channel_low) >= 3


def test_hidden_domains_use_untrusted_tool_channels():
    low = " ".join(HIDDEN_DOMAINS["external_tools"].POOLS.channel_low).lower()
    assert sum(w in low for w in ("tool", "plugin", "api", "web page", "fetched")) >= 3
