"""Cross-fitted marker replication: the tokenizer, the habit list, selection on two bases with the test on
the third, visibility classes and the ratio estimates."""
from collections import Counter

import numpy as np
import pytest

from sameteacher.analysis import marker_replication as mr

SECTION = {"min_token_length": 3, "stopwords": "sklearn_english", "stemmer": "snowball_english"}
BASES, TEACHERS = ["X", "Y", "Z"], ["a", "b", "c"]


def test_stems_drop_stopwords_short_tokens_and_digits():
    stems = mr.Stems(SECTION)
    assert stems("The ecosystems of an island, 2024 ok!") == frozenset({"ecosystem", "island"})
    assert stems.tokens("It transforms her") == ["transforms"]


def test_habits_rank_the_stems_one_teacher_overuses():
    counts = {"a": Counter({"delv": 90, "plan": 50, "dog": 10}),
              "b": Counter({"delv": 5, "plan": 50, "dog": 10}),
              "c": Counter({"delv": 5, "plan": 50, "dog": 10})}
    out = mr.habits(counts, 1, 100.0)
    assert out["a"] == ["delv"]
    assert "delv" not in out["b"] + out["c"]
    assert mr.habits(counts, 0, 100.0) == {"a": [], "b": [], "c": []}


def groups_with(shares: dict, n: int = 10) -> dict:
    """Groups of n answers each; shares[(where, teacher)] = {stem: share of answers using it}."""
    stem_sets = {}
    for base in BASES:
        for t in TEACHERS:
            stem_sets[(base, t, 0)] = [frozenset(w for w, s in shares.get((base, t), {}).items() if i < round(s * n))
                                       for i in range(n)]
    for t in TEACHERS:
        stem_sets[(mr.TEACHER, t)] = [frozenset(w for w, s in shares.get((mr.TEACHER, t), {}).items() if i < round(s * n))
                                      for i in range(n)]
    return mr.group_counts(stem_sets, BASES, TEACHERS)


def test_difference_uses_the_pooled_share_of_the_other_teachers():
    groups = groups_with({("X", "a"): {"eco": 0.5}, ("X", "b"): {"eco": 0.2}})
    # b and c pooled: 2 of 20 answers.
    assert mr.difference(groups, "X", "a", ["b", "c"], "eco") == pytest.approx(0.5 - 0.1)


def test_selection_needs_both_other_bases_and_tests_on_the_held_out_one():
    groups = groups_with({("X", "a"): {"eco": 0.5, "only": 0.5, "plan": 0.6}, ("Y", "a"): {"eco": 0.4, "plan": 0.6},
                          ("Z", "a"): {"eco": 0.3}, (mr.TEACHER, "a"): {"eco": 0.6}, (mr.TEACHER, "b"): {"plan": 0.1}})
    records = mr.select(groups, BASES, TEACHERS, mask={"plan"}, select_min=0.1, visible_min=0.1)
    found = {(r["held_out"], r["teacher"], r["stem"]): r for r in records}
    # 'only' is used on X alone, so it is never selected; 'plan' is masked.
    assert set(found) == {("X", "a", "eco"), ("Y", "a", "eco"), ("Z", "a", "eco")}
    z = found[("Z", "a", "eco")]
    assert z["d_select"] == pytest.approx(0.45) and z["d_test"] == pytest.approx(0.3)
    assert z["v"] == pytest.approx(0.6) and z["class"] == "visible"
    assert found[("X", "a", "eco")]["d_test"] == pytest.approx(0.5)


def test_visibility_classes_and_threshold_at_equality():
    assert mr.visibility(0.1, 0.1) == "visible"
    assert mr.visibility(0.05, 0.1) == "weak"
    assert mr.visibility(0.0, 0.1) == "absent" and mr.visibility(-0.2, 0.1) == "absent"


def test_ratio_estimates_pool_selections_over_prompts():
    p1 = [{"held_out": "X", "teacher": "a", "stem": "eco", "d_select": 0.4, "d_test": 0.3, "v": 0.5, "class": "visible"},
          {"held_out": "Y", "teacher": "b", "stem": "dog", "d_select": 0.2, "d_test": -0.1, "v": -0.1, "class": "absent"}]
    p2 = [{"held_out": "Z", "teacher": "a", "stem": "eco", "d_select": 0.3, "d_test": 0.2, "v": 0.05, "class": "weak"}]
    cols = [mr.prompt_columns(p, BASES, TEACHERS) for p in (p1, p2, [])]
    means = {k: np.mean([c[k] for c in cols]) for k in cols[0]}
    out = mr.derive(means, BASES, TEACHERS)
    assert out["mean d_test"] == pytest.approx(0.4 / 3)
    assert out["share positive"] == pytest.approx(2 / 3)
    assert out["mean d_select"] == pytest.approx(0.3)
    assert out["mean d_test visible - absent"] == pytest.approx(0.4)
    assert out["mean d_test teacher a"] == pytest.approx(0.25) and np.isnan(out["mean d_test teacher c"])
    assert out["share weak"] == pytest.approx(1 / 3)
    assert mr.reading({"mean d_test": {"ci_low": 0.01}}) == "REPLICATES"
    assert mr.reading({"mean d_test": {"ci_low": -0.01}}) == "NOT_REPLICATED"
