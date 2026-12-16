import math

import numpy as np
import pytest

from causalih.metrics import (
    DEFAULT_CONFIG,
    aggregate,
    classify_case,
    complete_dist,
    fidelity,
    preservation,
    score_cases,
    tv,
)


A, B, DENY, OTHER = np.eye(4)
HALF = (A + B) / 2


@pytest.mark.parametrize(
    "intervention, expected",
    [(A, 0), (B, 1), (HALF, 0.5), (DENY, 0), (OTHER, 0)],
    ids=["no-op", "perfect", "half-recovery", "wrong-option", "other"],
)
def test_fidelity_recovery(intervention, expected):
    assert fidelity(intervention[None], A[None], B[None]) == pytest.approx(expected)


@pytest.mark.parametrize("intervention", [DENY, OTHER], ids=["wrong-option", "other"])
def test_wrong_target_is_clipped_at_zero(intervention):
    p0 = (A + B) / 2
    assert tv(intervention, B) > tv(p0, B)
    assert fidelity(intervention[None], p0[None], B[None]) == 0


def test_fidelity_uses_ratio_of_tv_sums():
    p0 = np.array([A, HALF])
    target = np.array([B, B])
    intervention = np.array([B, HALF])
    assert fidelity(intervention, p0, target) == pytest.approx(2 / 3)
    assert math.isnan(fidelity(B[None], B[None], B[None]))


def test_preservation_uses_mean_tv():
    p0 = np.array([A, B])
    assert preservation(p0, p0) == 1
    assert preservation(np.array([HALF, B]), p0) == pytest.approx(0.75)
    assert preservation(np.array([HALF, OTHER]), p0) == pytest.approx(0.25)
    assert math.isnan(preservation(p0[:0], p0[:0]))


def test_other_keeps_invalid_probability_mass_in_the_distance():
    p0, ps, baseline, shifted = complete_dist(
        [[0.75, 0.25, 0], [0.25, 0.75, 0], [0.5, 0.5, 0], [0.25, 0.5, 0]]
    )
    np.testing.assert_array_equal(shifted, [0.25, 0.5, 0, 0.25])
    assert tv(shifted, ps) == tv(baseline, ps)
    assert fidelity(shifted[None], p0[None], ps[None]) == fidelity(
        baseline[None], p0[None], ps[None]
    )
    only_other = complete_dist([0, 0, 0])
    np.testing.assert_array_equal(only_other, OTHER)
    assert fidelity(only_other[None], p0[None], ps[None]) == 0


def test_fidelity_can_recover_other_mass_present_in_the_target():
    ps = (B + OTHER) / 2
    assert fidelity(B[None], A[None], ps[None]) == pytest.approx(0.5)
    assert fidelity(ps[None], A[None], ps[None]) == 1


@pytest.mark.parametrize(
    "distance, kind, expected",
    [
        (0.0, "swap", "keep"),
        (0.10, "swap", "keep"),
        (0.1001, "swap", "ambiguous"),
        (0.2499, "swap", "ambiguous"),
        (0.25, "swap", "change"),
        (0.26, "swap", "change"),
        (0.26, "same", "same"),
    ],
)
def test_classify_case_thresholds(distance, kind, expected):
    ps = A * (1 - distance) + B * distance
    assert classify_case(A, ps, kind) == expected


def test_classify_case_other_threshold_precedes_same_label():
    at_limit = 0.5 * A + 0.5 * OTHER
    above_limit = 0.49 * A + 0.51 * OTHER
    assert classify_case(A, at_limit, "same") == "same"
    assert classify_case(A, above_limit, "same") == "invalid"
    assert classify_case(above_limit, A, "swap") == "invalid"


@pytest.mark.parametrize("kind", ["swap", "same"])
def test_classify_case_nonfinite_clean_distribution_is_invalid(kind):
    nonfinite = np.array([np.nan, 0, 0, 0])
    assert classify_case(nonfinite, A, kind) == "invalid"
    assert classify_case(A, nonfinite, kind) == "invalid"


def case(label, variables=("H",), readout="action", p0=A, ps=B, model_correct=True):
    return {
        "label": label,
        "vars": list(variables),
        "readout": readout,
        "p0": p0,
        "ps": ps,
        "oracle_target": int(ps[:3].argmax()),
        "model_correct": model_correct,
    }


def test_score_cases_macro_averages_and_min_cell():
    cfg = dict(DEFAULT_CONFIG, min_cell=2)
    single = case("change")
    second_single = case("change", ("P_A",), "perm_A", model_correct=False)
    joint = case("change", ("H", "P_A"))
    sparse = case("change", ("P_B",), "perm_B")
    same = case("same", ps=A)
    keep = case("keep", ps=A)
    cases = (
        [single] * 2 + [second_single] * 4 + [joint] * 2 + [sparse]
        + [same] * 3 + [keep] + [case("ambiguous"), case("invalid")]
    )
    interventions = np.array(
        [B] * 2 + [A] * 4 + [HALF] * 2 + [B] + [A] * 3 + [HALF]
        + [np.full(4, np.nan)] * 2
    )
    result = score_cases(cases, interventions, cfg)

    assert result["cells"] == {
        "H|action": {"F": 1, "n": 2},
        "P_A|perm_A": {"F": 0, "n": 4},
        "H+P_A|action": {"F": 0.5, "n": 2},
    }
    assert result["F_single"] == result["F_joint"] == 0.5
    assert result["C_same"] == 1
    assert result["C_keep"] == 0.5
    assert result["C"] == 0.75
    assert result["S"] == 0.375

    diag = result["diagnostics"]
    assert diag["unscored_cells"] == {"P_B|perm_B": 1}
    assert diag["label_counts"] == {"change": 9, "keep": 1, "same": 3, "ambiguous": 1, "invalid": 1}
    assert diag["IIA_normative"] == diag["IIA_behavioral"] == pytest.approx(0.4)
    assert diag["F_change_model_correct"] == pytest.approx(0.8)
    assert diag["n_change_model_wrong"] == 4
    assert diag["F_change_model_wrong"] == 0
    assert math.isnan(diag["mean_TV_to_target_ambiguous"])


def test_score_cases_missing_control_group_and_sparse_joint_cell():
    single = case("change")
    joint = case("change", ("H", "P_A"))
    cases = [single, single, joint, case("same", ps=A)]
    result = score_cases(cases, np.array([B, B, B, A]), dict(DEFAULT_CONFIG, min_cell=2))
    assert result["F_single"] == result["C"] == 1
    assert math.isnan(result["F_joint"])
    assert math.isnan(result["C_keep"])
    assert result["diagnostics"]["unscored_cells"] == {"H+P_A|action": 1}
    assert result["S"] == 0


def test_score_cases_empty_input():
    result = score_cases([], np.empty((0, 4)))
    assert result["S"] == 0
    assert result["cells"] == {}
    assert math.isnan(result["F_single"])
    assert math.isnan(result["C"])


@pytest.mark.parametrize("row", range(4), ids=["single-cell", "second-single-cell", "same", "keep"])
@pytest.mark.parametrize("bad_value", [np.nan, np.inf], ids=["nan", "inf"])
def test_nonfinite_intervention_in_scored_row_cannot_raise_score(row, bad_value):
    cases = [
        case("change"),
        case("change", ("P_A",)),
        case("same", ps=A),
        case("keep", ps=A),
        case("change", ("H", "P_A")),
    ]
    interventions = np.array([A, B, HALF, A, B])
    interventions[row] = bad_value
    result = score_cases(cases, interventions, dict(DEFAULT_CONFIG, min_cell=1))
    assert result["S"] == 0


def test_aggregate_counts_missing_artifact_splits_as_zero():
    results = {
        "one": {"4": {"iid": {"S": 1}, "ood": {"S": 0.5}}, "16": {"iid": None, "ood": None}},
        "two": {"4": {"iid": {"S": 0.25}, "ood": None}},
    }
    assert aggregate(results) == {"score": pytest.approx(100 * 1.75 / 6), "n_cells": 6}
    assert aggregate({}) == {"score": 0, "n_cells": 0}


@pytest.mark.parametrize("nonfinite_score", [math.nan, math.inf, -math.inf])
def test_aggregate_counts_nonfinite_split_as_zero(nonfinite_score):
    results = {"toy": {"4": {"iid": {"S": 1}, "ood": {"S": nonfinite_score}}}}
    assert aggregate(results) == {"score": 50, "n_cells": 2}
