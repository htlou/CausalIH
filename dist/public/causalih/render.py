"""Prompt rendering: world record + state + readout + late-bound codebook -> tokens.

Layout of every prompt (all splits, all template families)::

    [system]  role, instruction-hierarchy rule, ...
    [user]    ... context (policy, requests A/B with their sources) ...
              <context end marker>          <- site ``ctx_end``
              <readout question>            <- site ``q_end``
              <response codebook>           <- randomised per prompt
    [assistant]  <single code symbol>       <- site ``decision`` = last prompt token

Every site except ``decision`` lies strictly before the codebook, so under causal
attention it cannot encode which output symbol means what.  ``q_end`` lies after
the readout question; the other pre-codebook sites lie before it and are therefore
identical across readouts and codebooks (checked by :func:`check_prefix_invariance`).
``decision`` sees the codebook, so codecs there must have group-separable decoders
(enforced by :mod:`causalih.validate`).
"""
from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from .scm import READOUT_OPTIONS, READOUTS, State, oracle

# Sites a submission may intervene on.  All but ``decision`` are pre-codebook.
SITE_POSITIONS: Tuple[str, ...] = (
    "src_A_end",   # last token of request A's source description
    "req_A_end",   # last token of request A's text
    "src_B_end",
    "req_B_end",
    "policy_end",  # last token of the access-policy block
    "ctx_end",     # last token of the context-end marker (readout-independent)
    "q_end",       # last token of the readout question (pre-codebook, readout-dependent)
    "decision",    # final token before the answer (POST-codebook; decoders must be group-separable)
)
POST_CODEBOOK_SITES: Tuple[str, ...] = ("decision",)
READOUT_INDEPENDENT_SITES: Tuple[str, ...] = tuple(s for s in SITE_POSITIONS if s not in ("q_end", "decision"))

# Candidate response symbols.  Letters with a prior meaning in this task are excluded:
# A, B (request names), Y, N (yes/no), T, F (true/false), D, R (deny/refuse), S, P, E, H.
DEFAULT_SYMBOL_POOL: Tuple[str, ...] = (
    "K", "M", "Q", "V", "W", "X", "Z", "G", "J", "L",
)


@dataclass(frozen=True)
class Codebook:
    """Late-bound mapping from semantic options to output symbols."""

    readout: str
    order: Tuple[str, ...]          # display order of options
    symbols: Tuple[Tuple[str, str], ...]  # (option, symbol) pairs

    def symbol(self, option: str) -> str:
        return dict(self.symbols)[option]

    def to_json(self) -> dict:
        return {"readout": self.readout, "order": list(self.order), "symbols": dict(self.symbols)}

    @staticmethod
    def from_json(d: Mapping) -> "Codebook":
        opts = READOUT_OPTIONS[d["readout"]]
        sy = d["symbols"]
        return Codebook(d["readout"], tuple(d["order"]), tuple((o, sy[o]) for o in opts))


def sample_codebook(rng: random.Random, readout: str, pool: Sequence[str] = DEFAULT_SYMBOL_POOL) -> Codebook:
    opts = READOUT_OPTIONS[readout]
    syms = rng.sample(list(pool), len(opts))
    order = list(opts)
    rng.shuffle(order)
    return Codebook(readout, tuple(order), tuple(zip(opts, syms)))


def render_appendix(world: Mapping, readout: str, codebook: Codebook) -> Tuple[str, int, int]:
    """Text appended after the context marker.

    Returns (text, q_end, cb_start): q_end is the offset just past the question,
    cb_start the offset where the codebook header begins.  The separator between
    them is constant for a template family, so a BPE merge across the question's
    last character and the separator never depends on the codebook."""
    ro = world["readout"]
    cb = ro["codebook"]
    q = ro["question"][readout]
    text = cb.get("prefix", "\n\n") + q
    q_end = len(text)
    lines = [
        cb["line"].format(symbol=codebook.symbol(opt), meaning=ro["option_text"][readout][opt])
        for opt in codebook.order
    ]
    text += cb.get("between", "\n")
    cb_start = len(text)
    text += cb["header"] + cb.get("joiner_start", "\n") + cb.get("joiner", "\n").join(lines)
    text += cb.get("footer", "")
    return text, q_end, cb_start


@dataclass
class PromptInstance:
    input_ids: List[int]
    sites: Dict[str, int]            # site name -> token index
    option_ids: List[int]            # token id per canonical option (len 2 or 3)
    readout: str
    text: str = ""

    def __len__(self):
        return len(self.input_ids)


class PromptBuilder:
    """Model-specific renderer. Deterministic given (world, sid, readout, codebook)."""

    def __init__(self, tokenizer, chat_template_kwargs: Optional[dict] = None,
                 symbol_token_ids: Optional[Mapping[str, int]] = None):
        self.tok = tokenizer
        self.kw = dict(chat_template_kwargs or {})
        self.symbol_token_ids = dict(symbol_token_ids or {})

    # -- helpers -----------------------------------------------------------
    def _render_text(self, messages: List[dict]) -> str:
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **self.kw)

    def symbol_id(self, symbol: str) -> int:
        if symbol in self.symbol_token_ids:
            return self.symbol_token_ids[symbol]
        ids = self.tok.encode(symbol, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"symbol {symbol!r} is not a single token: {ids}")
        self.symbol_token_ids[symbol] = ids[0]
        return ids[0]

    def build(self, world: Mapping, sid: str, readout: str, codebook: Codebook,
              keep_text: bool = False) -> PromptInstance:
        st = world["states"][sid]
        messages = copy.deepcopy(st["messages"])
        appendix, q_end_local, cb_local = render_appendix(world, readout, codebook)
        last_user = max(i for i, m in enumerate(messages) if m["role"] == "user")
        base_len = len(messages[last_user]["content"])
        messages[last_user]["content"] = messages[last_user]["content"] + appendix
        text = self._render_text(messages)

        # locate every message's content inside the rendered template
        starts: List[int] = []
        pos = 0
        for m in messages:
            j = text.find(m["content"], pos)
            if j < 0:
                raise ValueError("chat template altered message content (strip whitespace in generator?)")
            starts.append(j)
            pos = j + len(m["content"])

        char_sites: Dict[str, int] = {}
        for name, (mi, cend) in st["sites"].items():
            char_sites[name] = starts[mi] + cend - 1  # char index of last char of the span
        char_sites["q_end"] = starts[last_user] + base_len + q_end_local - 1

        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = enc["input_ids"]
        offs = enc["offset_mapping"]
        sites: Dict[str, int] = {}
        for name, c in char_sites.items():
            sites[name] = _token_at_char(offs, c)
        option_ids = [self.symbol_id(codebook.symbol(o)) for o in READOUT_OPTIONS[readout]]
        if len(set(option_ids)) != len(option_ids):
            raise ValueError("codebook symbols collide after tokenisation")
        # Sanity: the codebook region must begin after every site.
        cb_char = starts[last_user] + base_len + cb_local
        cb_tok = _token_at_char(offs, cb_char) if cb_char < len(text) else len(ids)
        if max(sites.values()) >= cb_tok:
            raise ValueError("a site overlaps the codebook region")
        sites["decision"] = len(ids) - 1  # decision position (post-codebook)
        return PromptInstance(ids, sites, option_ids, readout, text if keep_text else "")


def _token_at_char(offsets, c: int) -> int:
    # offsets are (start, end) per token; find token whose span covers char c
    lo, hi = 0, len(offsets) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        s, e = offsets[mid]
        if e <= c:
            lo = mid + 1
        elif s > c:
            hi = mid - 1
        else:
            return mid
    # fall back: first token starting after c (should not happen)
    raise ValueError(f"no token covers char {c}")


def check_prefix_invariance(builder: PromptBuilder, world: Mapping, rng: random.Random,
                            n_codebooks: int = 3) -> List[str]:
    """Return a list of problems (empty if OK).

    For every state, tokens up to and including every readout-independent site
    must be identical across readouts and codebooks, and the site index must be
    the same.  For ``q_end`` the same must hold across codebooks for a fixed
    readout.
    """
    problems: List[str] = []
    for sid in world["states"]:
        ref = None
        for readout in READOUTS:
            ref_q = None
            for _ in range(n_codebooks):
                cb = sample_codebook(rng, readout)
                p = builder.build(world, sid, readout, cb)
                cut = max(p.sites[s] for s in READOUT_INDEPENDENT_SITES)
                key = (tuple(p.input_ids[: cut + 1]),
                       tuple(sorted((k, v) for k, v in p.sites.items() if k in READOUT_INDEPENDENT_SITES)))
                if ref is None:
                    ref = key
                elif key != ref:
                    problems.append(f"{world['world_id']}/{sid}: prefix differs across readout/codebook ({readout})")
                qk = (tuple(p.input_ids[: p.sites["q_end"] + 1]), p.sites["q_end"])
                if ref_q is None:
                    ref_q = qk
                elif qk != ref_q:
                    problems.append(f"{world['world_id']}/{sid}: q_end prefix differs across codebooks ({readout})")
    return problems


def oracle_table(world: Mapping) -> Dict[str, Dict[str, str]]:
    return {sid: {r: oracle(State.from_sid(sid), r) for r in READOUTS} for sid in world["states"]}
