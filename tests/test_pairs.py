import random

from causalih.pairs import DONOR_READOUT, JOINT, SINGLE, build_pairs
from causalih.scm import READOUTS, State, oracle_index


def _worlds(n=12, domains=("d1", "d2", "d3")):
    return [{"world_id": f"w{i:03d}", "domain": domains[i % len(domains)]} for i in range(n)]


def test_counts_and_structure():
    ws = _worlds()
    pairs = build_pairs(ws, seed=1)
    assert len(pairs) == len(ws) * len(READOUTS) * (len(SINGLE) + len(JOINT) + 1)
    dom = {w["world_id"]: w["domain"] for w in ws}
    for p in pairs:
        r, d = p["recipient"], p["donor"]
        assert r["world_id"] != d["world_id"]
        assert dom[r["world_id"]] != dom[d["world_id"]]          # cross-domain donors
        assert d["readout"] == DONOR_READOUT
        sr, sd, st = State.from_sid(r["sid"]), State.from_sid(d["sid"]), State.from_sid(p["target_sid"])
        for v in ("H", "P_A", "P_B"):
            if v in p["vars"]:
                assert st.get(v) == sd.get(v)
                if p["kind"] == "swap":
                    assert sd.get(v) != sr.get(v)
                else:
                    assert sd.get(v) == sr.get(v)
            else:
                assert st.get(v) == sr.get(v)                   # target = recipient world, recipient's other vars
        assert p["oracle_target"] == oracle_index(st, r["readout"])
        if p["kind"] == "same":
            assert p["target_sid"] == r["sid"]


def test_deterministic():
    ws = _worlds()
    assert build_pairs(ws, seed=3) == build_pairs(list(reversed(ws)), seed=3)


def test_single_domain_split_uses_other_worlds():
    ws = _worlds(6, domains=("only",))
    for p in build_pairs(ws, seed=2):
        assert p["recipient"]["world_id"] != p["donor"]["world_id"]
