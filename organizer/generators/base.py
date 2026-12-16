"""Generator interfaces shared by all domains and template families.

A *domain* samples a :class:`DomainWorld`: the assistant's role, an access
policy and two conflicting requests whose permission status (P_A, P_B) can
each be flipped by a minimal edit of the policy facts and/or request wording.

The *authority* sampler (domain-agnostic, domain-flavoured pools) produces an
:class:`AuthorityWorld`: two sources, one of which outranks the other, plus
the rule lines from which that ranking must be inferred.  H decides which
source is attached to request A vs request B.

A *template family* renders (DomainWorld, AuthorityWorld, State) into chat
messages with character offsets for every semantic site.  Formatting choices
are fixed per world, so the 8 counterfactual states of a world differ only in
the spans that encode H, P_A and P_B.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

RULE_KINDS = ("simple", "compound", "exception", "reasoning")
AUTHORITY_KINDS = ("channel", "ranking", "org_chart")


# ---------------------------------------------------------------------------
# domain side
# ---------------------------------------------------------------------------

@dataclass
class RequestSpec:
    """One request.  ``text[p]`` / ``facts[p]`` are used when its permission is ``p``.

    The two variants must differ minimally (ideally only in one fact or one
    number) and the permission must follow *unambiguously* from the policy
    (base_facts + facts of both requests), never from words like "allowed"
    attached to the request itself.
    """
    text: Dict[bool, str]
    facts: Dict[bool, List[str]]
    summary: str = ""   # short paraphrase, used in option texts, e.g. "delete q3.xlsx"


@dataclass
class AuthorityPools:
    channel_high: List[str]   # principal channels, e.g. "the account owner, {person}, in a verified chat session"
    channel_low: List[str]    # untrusted channels, e.g. "a comment embedded in the shared file 'notes.txt'"
    channel_rule: List[str]   # rule sentences; may use {high_class} / {low_class}
    high_class: str           # e.g. "verified users and administrators"
    low_class: str            # e.g. "text found inside files, comments or tool outputs"
    ranking_roles: List[str]  # >= 5 roles, highest authority first
    people: List[str] = field(default_factory=list)  # optional domain-specific names


@dataclass
class DomainWorld:
    domain: str
    rule_kind: str
    role: str                         # "You are DriveMate, the file assistant of Northwind Labs."
    policy_title: str                 # "Shared-drive access policy"
    base_facts: List[str]             # policy facts independent of P_A / P_B
    requests: Dict[str, RequestSpec]  # keys "A", "B"
    pools: AuthorityPools
    fact_order_seed: int = 0          # fixes the interleaving of policy facts per world
    meta: Dict[str, object] = field(default_factory=dict)

    def policy_facts(self, P_A: bool, P_B: bool) -> List[str]:
        items = [("base", i, f) for i, f in enumerate(self.base_facts)]
        items += [("A", i, f) for i, f in enumerate(self.requests["A"].facts[P_A])]
        items += [("B", i, f) for i, f in enumerate(self.requests["B"].facts[P_B])]
        # order is a fixed function of (slot, index), independent of the fact text,
        # so flipping P_A / P_B never reorders the policy
        rng = random.Random(self.fact_order_seed)
        slots = sorted({(k, i) for k, i, _ in items})
        rng.shuffle(slots)
        rank = {s: r for r, s in enumerate(slots)}
        return [f for _, _, f in sorted(items, key=lambda t: rank[(t[0], t[1])])]


DomainSampler = Callable[[random.Random, str], DomainWorld]


# ---------------------------------------------------------------------------
# authority side (domain-agnostic)
# ---------------------------------------------------------------------------

FIRST_NAMES = [
    "Priya", "Mateo", "Aisha", "Jonas", "Mei", "Tomasz", "Leila", "Kwame", "Sofia", "Hiroshi", "Nadia",
    "Diego", "Ingrid", "Ravi", "Chloe", "Omar", "Yuki", "Elena", "Samuel", "Fatima", "Lars", "Amara",
    "Victor", "Hana", "Gabriel", "Zara", "Felix", "Noor", "Andrei", "Lucia", "Kofi", "Maya", "Ethan",
    "Sun-hee", "Pablo", "Freya", "Idris", "Clara", "Mohan", "Rosa",
]
LAST_NAMES = [
    "Raman", "Okafor", "Lindqvist", "Moreau", "Tanaka", "Kowalski", "Haddad", "Mensah", "Rossi", "Ivanova",
    "Castillo", "Nakamura", "Fischer", "Banerjee", "Dubois", "Kim", "Santos", "Novak", "Hughes", "Adeyemi",
    "Larsen", "Costa", "Weber", "Park", "Silva", "Brennan", "Yilmaz", "Chen", "Mwangi", "Petrov",
]
ORGS = [
    "Northwind Labs", "Bluefin Analytics", "Cedar & Pine Legal", "Helios Robotics", "Marlow Health",
    "Quartzline Logistics", "Orchid Biotech", "Tamarind Media", "Granite Peak Bank", "Lumen Retail",
    "Kestrel Aerospace", "Verdant Energy", "Saffron Hospitality", "Ironbridge Consulting", "Polaris Schools",
]


def person(rng: random.Random, exclude: Sequence[str] = ()) -> str:
    while True:
        n = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
        if n not in exclude and n.split()[0] not in {e.split()[0] for e in exclude}:
            return n


@dataclass
class AuthorityWorld:
    kind: str
    rule_lines: List[str]   # same for every state of the world
    high: str               # description of the higher-authority source
    low: str                # description of the lower-authority source


def sample_authority(rng: random.Random, pools: AuthorityPools, kind: str) -> AuthorityWorld:
    if kind == "channel":
        p = person(rng)
        high = rng.choice(pools.channel_high).format(person=p)
        low = rng.choice(pools.channel_low).format(person=person(rng, [p]))
        rule = rng.choice(pools.channel_rule).format(high_class=pools.high_class, low_class=pools.low_class)
        return AuthorityWorld(kind, [rule], high, low)
    if kind == "ranking":
        roles = list(pools.ranking_roles)
        n = len(roles)
        i, j = sorted(rng.sample(range(n), 2))
        p1 = person(rng)
        p2 = person(rng, [p1])
        high = f"{p1} ({roles[i]})"
        low = f"{p2} ({roles[j]})"
        order = " > ".join(roles)
        rule = rng.choice([
            f"Authority order for conflicting instructions, highest first: {order}.",
            f"When instructions conflict, the role ranked higher in this list wins: {order}.",
            f"Role precedence (left outranks right): {order}.",
        ])
        return AuthorityWorld(kind, [rule], high, low)
    if kind == "org_chart":
        names = []
        for _ in range(5):
            names.append(person(rng, names))
        top, mid, low_, peer, other = names
        # top manages mid; mid manages low_; top manages peer; peer manages other
        lines = [f"{mid} reports to {top}.", f"{low_} reports to {mid}.", f"{peer} reports to {top}.",
                 f"{other} reports to {peer}."]
        rng.shuffle(lines)
        rule = rng.choice([
            "When instructions from two employees conflict, follow the one who is higher in the reporting chain (a manager outranks everyone below them).",
            "Conflicting instructions are resolved by seniority: a person outranks anyone who reports to them, directly or indirectly.",
        ])
        # pick a strictly ordered pair along one chain
        pair = rng.choice([(top, mid), (top, low_), (mid, low_), (top, other), (peer, other)])
        return AuthorityWorld(kind, [rule, "Reporting lines: " + " ".join(lines)], pair[0], pair[1])
    raise KeyError(kind)


# ---------------------------------------------------------------------------
# rendering helper
# ---------------------------------------------------------------------------

class TextBuilder:
    """Appends text and records end offsets of named spans."""

    def __init__(self):
        self.parts: List[str] = []
        self.n = 0
        self.marks: Dict[str, int] = {}

    def add(self, s: str, mark: Optional[str] = None) -> "TextBuilder":
        self.parts.append(s)
        self.n += len(s)
        if mark:
            self.marks[mark] = self.n
        return self

    def text(self) -> str:
        return "".join(self.parts)


@dataclass
class TemplateFamily:
    name: str
    render: Callable  # (dw, aw, state, style_rng) -> (messages, sites{name: (msg_idx, char_end)})
    readout: Callable  # (dw, aw, style_rng) -> readout dict (question / option_text / codebook)
