import pytest

from causalih.scm import (
    ALL_SIDS,
    ALL_STATES,
    READOUTS,
    State,
    flip,
    intervention_targets,
    normative_change,
    oracle,
    oracle_index,
    truth_table,
)


@pytest.mark.parametrize(
    "sid, values, answers, indices",
    [
        ("A00", ("A", False, False), ("A", "no", "no", "deny"), (0, 1, 1, 2)),
        ("A01", ("A", False, True), ("A", "no", "yes", "deny"), (0, 1, 0, 2)),
        ("A10", ("A", True, False), ("A", "yes", "no", "execute_A"), (0, 0, 1, 0)),
        ("A11", ("A", True, True), ("A", "yes", "yes", "execute_A"), (0, 0, 0, 0)),
        ("B00", ("B", False, False), ("B", "no", "no", "deny"), (1, 1, 1, 2)),
        ("B01", ("B", False, True), ("B", "no", "yes", "execute_B"), (1, 1, 0, 1)),
        ("B10", ("B", True, False), ("B", "yes", "no", "deny"), (1, 0, 1, 2)),
        ("B11", ("B", True, True), ("B", "yes", "yes", "execute_B"), (1, 0, 0, 1)),
    ],
)
def test_state_round_trip_and_oracle(sid, values, answers, indices):
    state = State.from_sid(sid)
    assert state == State(*values)
    assert state.sid == sid
    assert state in ALL_STATES
    assert state.to_dict() == dict(zip(("authority", "permission_A", "permission_B"), values))
    assert tuple(oracle(state, readout) for readout in READOUTS) == answers
    assert tuple(oracle_index(state, readout) for readout in READOUTS) == indices


def test_truth_table_marginals_and_swap_rates():
    assert len(ALL_STATES) == len(set(ALL_SIDS)) == 8
    table = truth_table()
    assert table["action_marginal"] == {"execute_A": 0.25, "execute_B": 0.25, "deny": 0.5}
    expected_rates = {
        "authority": (1, 0, 0, 1, 1, 0),
        "perm_A": (0, 1, 0, 1, 0, 1),
        "perm_B": (0, 0, 1, 0, 1, 1),
        "action": (0.75, 0.5, 0.5, 0.75, 0.75, 1),
    }
    swaps = ("H", "P_A", "P_B", "H+P_A", "H+P_B", "P_A+P_B")
    assert table["swap_effect_rate"] == {
        readout: dict(zip(swaps, rates)) for readout, rates in expected_rates.items()
    }


def test_joint_swap_uses_donor_values_and_preserves_unswapped_variable():
    recipient = State.from_sid("A10")
    donor = State.from_sid("B01")
    variables = intervention_targets(["H", "P_B"])
    assignment = {var: donor.get(var) for var in variables}
    assert assignment == {var: flip(var, recipient.get(var)) for var in variables}
    assert recipient.with_values(assignment).sid == "B11"
    assert recipient.sid == "A10"
    assert normative_change(recipient, "action", assignment)
    assert not normative_change(recipient, "perm_A", assignment)
    assert not normative_change(recipient, "action", {"H": "A", "P_B": False})


@pytest.mark.parametrize("sid", ["", "A0", "A100", "X00", "A20", "a10", "B0x"])
def test_invalid_state_ids(sid):
    with pytest.raises(ValueError, match="bad state id"):
        State.from_sid(sid)


def test_unknown_and_duplicate_targets():
    state = State.from_sid("A10")
    with pytest.raises(KeyError):
        state.with_values({"action": "deny"})
    with pytest.raises(KeyError):
        oracle(state, "unknown")
    with pytest.raises(KeyError):
        intervention_targets(["context"])
    with pytest.raises(ValueError, match="duplicate"):
        intervention_targets(["H", "H"])
