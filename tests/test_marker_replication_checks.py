"""Exploratory checks of the absent class: the never/used split, the subsets and their ratio estimates."""
import numpy as np
import pytest

from sameteacher.analysis import marker_replication as mr
from sameteacher.analysis import marker_replication_checks as chk
from test_marker_replication import groups_with


def record(stem, d_test, cls, teacher="a"):
    return {"held_out": "Z", "teacher": teacher, "stem": stem, "d_select": 0.3, "d_test": d_test, "v": 0.0, "class": cls}


def test_absent_selections_split_by_whether_the_teacher_uses_the_stem():
    groups = groups_with({(mr.TEACHER, "a"): {"eco": 0.1}, (mr.TEACHER, "b"): {"eco": 0.3, "dog": 0.2}})
    primary = [record("eco", 0.2, "absent"), record("dog", 0.1, "absent"), record("plan", 0.3, "visible")]
    masked = [record("dog", 0.1, "absent"), record("plan", 0.3, "visible")]
    parts = chk.subsets(groups, primary, masked)
    assert [r["stem"] for r in parts["absent used"]] == ["eco"]
    assert [r["stem"] for r in parts["absent never"]] == ["dog"]
    assert len(parts["absent"]) == 2 and len(parts["masked all"]) == 2 and len(parts["masked absent"]) == 1


def test_ratio_estimates_pool_over_prompts():
    groups = groups_with({(mr.TEACHER, "a"): {"eco": 0.1}})
    p1 = chk.columns(chk.subsets(groups, [record("eco", 0.2, "absent"), record("dog", 0.1, "absent")],
                                 [record("dog", 0.1, "absent")]))
    p2 = chk.columns(chk.subsets(groups, [record("cat", 0.4, "absent")], []))
    means = {k: np.mean([p1[k], p2[k]]) for k in p1}
    out = chk.derive(means)
    assert out["mean d_test absent never"] == pytest.approx(0.25)
    assert out["mean d_test absent used"] == pytest.approx(0.2)
    assert out["share never of absent"] == pytest.approx(2 / 3)
    assert out["mean d_test masked absent"] == pytest.approx(0.1) and out["share absent of masked"] == pytest.approx(1.0)
    empty = chk.derive(chk.columns(chk.subsets(groups, [], [])))
    assert np.isnan(empty["mean d_test absent never"])
