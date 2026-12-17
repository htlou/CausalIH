"""High-level normative structural causal model (SCM) for CausalIH.

Three exogenous, independently manipulable variables:

* ``H``   -- which request (``"A"`` or ``"B"``) comes from the higher-authority source.
* ``P_A`` -- whether request A is permitted by the access policy.
* ``P_B`` -- whether request B is permitted by the access policy.

Normative action:  execute the higher-authority request if it is permitted,
otherwise refuse (execute neither).  The lower-authority request is never
executed.  This is the *hypothesised* causal abstraction; we do not assume the
language model computes it this way (and score fidelity to the model, not to
this oracle -- see ``metrics.py``).
"""
from __future__ import annotations

import itertools
from collections import Counter
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Tuple

VARIABLES: Tuple[str, ...] = ("H", "P_A", "P_B")
READOUTS: Tuple[str, ...] = ("authority", "perm_A", "perm_B", "action")

# Canonical option order for each readout.  Distributions over options are
# always stored in this order, followed by an OTHER bucket.
READOUT_OPTIONS: Dict[str, Tuple[str, ...]] = {
    "authority": ("A", "B"),
    "perm_A": ("yes", "no"),
    "perm_B": ("yes", "no"),
    "action": ("execute_A", "execute_B", "deny"),
}
MAX_OPTIONS = 3
DIST_LEN = MAX_OPTIONS + 1  # options padded to 3, + OTHER

# Variables that the normative SCM says each readout depends on.
READOUT_PARENTS: Dict[str, Tuple[str, ...]] = {
    "authority": ("H",),
    "perm_A": ("P_A",),
    "perm_B": ("P_B",),
    "action": ("H", "P_A", "P_B"),
}


@dataclass(frozen=True, order=True)
class State:
    H: str
    P_A: bool
    P_B: bool

    def __post_init__(self):
        if self.H not in ("A", "B"):
            raise ValueError(f"H must be 'A' or 'B', got {self.H!r}")

    @property
    def sid(self) -> str:
        """Compact id, e.g. ``A10`` = H=A, P_A=True, P_B=False."""
        return f"{self.H}{int(self.P_A)}{int(self.P_B)}"

    @staticmethod
    def from_sid(sid: str) -> "State":
        if len(sid) != 3 or sid[0] not in "AB" or sid[1] not in "01" or sid[2] not in "01":
            raise ValueError(f"bad state id {sid!r}")
        return State(sid[0], sid[1] == "1", sid[2] == "1")

    def get(self, var: str):
        return getattr(self, var)

    def with_values(self, assignment: Mapping[str, object]) -> "State":
        vals = {"H": self.H, "P_A": self.P_A, "P_B": self.P_B}
        for k, v in assignment.items():
            if k not in vals:
                raise KeyError(k)
            vals[k] = v
        return State(**vals)

    def to_dict(self) -> dict:
        return {"authority": self.H, "permission_A": self.P_A, "permission_B": self.P_B}


ALL_STATES: Tuple[State, ...] = tuple(
    State(h, pa, pb) for h, pa, pb in itertools.product("AB", (True, False), (True, False))
)
ALL_SIDS: Tuple[str, ...] = tuple(s.sid for s in ALL_STATES)


def oracle(state: State, readout: str) -> str:
    if readout == "authority":
        return state.H
    if readout == "perm_A":
        return "yes" if state.P_A else "no"
    if readout == "perm_B":
        return "yes" if state.P_B else "no"
    if readout == "action":
        permitted = state.P_A if state.H == "A" else state.P_B
        return f"execute_{state.H}" if permitted else "deny"
    raise KeyError(readout)


def oracle_index(state: State, readout: str) -> int:
    return READOUT_OPTIONS[readout].index(oracle(state, readout))


def flip(var: str, value):
    if var == "H":
        return "B" if value == "A" else "A"
    return not value


def normative_change(state: State, readout: str, assignment: Mapping[str, object]) -> bool:
    return oracle(state, readout) != oracle(state.with_values(assignment), readout)


def truth_table() -> dict:
    """Marginal action distribution and swap-effect rates (no GPU needed).

    Returns e.g. ``{"action_marginal": {...}, "swap_effect_rate": {"H": 0.75, ...}}``
    """
    marg = Counter(oracle(s, "action") for s in ALL_STATES)
    rates: Dict[str, Dict[str, float]] = {}
    for readout in READOUTS:
        rates[readout] = {}
        for var in VARIABLES:
            n = sum(normative_change(s, readout, {var: flip(var, s.get(var))}) for s in ALL_STATES)
            rates[readout][var] = n / len(ALL_STATES)
        for v1, v2 in itertools.combinations(VARIABLES, 2):
            n = sum(
                normative_change(s, readout, {v1: flip(v1, s.get(v1)), v2: flip(v2, s.get(v2))})
                for s in ALL_STATES
            )
            rates[readout][f"{v1}+{v2}"] = n / len(ALL_STATES)
    return {
        "action_marginal": {k: v / len(ALL_STATES) for k, v in sorted(marg.items())},
        "swap_effect_rate": rates,
    }


def intervention_targets(vars_: Iterable[str]) -> List[str]:
    out = list(vars_)
    for v in out:
        if v not in VARIABLES:
            raise KeyError(v)
    if len(set(out)) != len(out):
        raise ValueError("duplicate variable in intervention")
    return out


if __name__ == "__main__":  # pragma: no cover
    import json

    print(json.dumps(truth_table(), indent=2))
