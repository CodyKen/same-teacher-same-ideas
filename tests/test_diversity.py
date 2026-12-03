"""Within-model diversity: spread is the mean pairwise distance between a group's own answers, distinct-2
counts bigrams within answers, and rows average members and pair each student with its untuned base, with
the human-data students of its base, and each second-stage student with its parent."""
import numpy as np
import pytest

from sameteacher.analysis import diversity as dv


def test_spread_is_the_mean_distance_over_pairs_of_different_answers():
    block = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    # Pairs (0,1) and (1,2) are sqrt(2) apart, pair (0,2) is 0 apart; each counted in both orders.
    assert dv.spread(block) == pytest.approx(4 * np.sqrt(2) / 6)
    with pytest.raises(ValueError):
        dv.spread(block[:1])


def test_distinct_counts_bigrams_within_answers_only():
    # Bigrams: (a b), (b a) | (a b), (b c). Three unique of four; no bigram spans two answers.
    assert dv.distinct(["A b a.", "a B c"]) == pytest.approx(3 / 4)
    assert np.isnan(dv.distinct(["one"]))


def test_rows_pair_students_with_their_untuned_base_and_second_stage_with_parent():
    keys = [("X", "untuned", 0), ("Y", "untuned", 0), ("X", "a", 0), ("Y", "a", 0), ("X", "human", 0),
            ("Y", "human", 0), ("X", "a>new150", 0)]
    rows = dv.row_members(keys, ["a"], ["new150"])
    assert rows["teacher students"] == [("X", "a", 0), ("Y", "a", 0)]
    assert rows["second-stage parents"] == [("X", "a", 0)]
    values = {("X", "untuned", 0): 0.70, ("Y", "untuned", 0): 0.60, ("X", "a", 0): 0.66, ("Y", "a", 0): 0.64,
              ("X", "human", 0): 0.50, ("Y", "human", 0): 0.40, ("X", "a>new150", 0): 0.55, ("teacher", "a"): 0.40}
    m = {}
    for stage in (dv.WRITTEN, dv.REWRITTEN):
        m |= {dv.column("spread", stage, k): v for k, v in values.items() if stage == dv.WRITTEN or k[0] != "teacher"}
    m |= {dv.column("distinct2", dv.WRITTEN, k): v for k, v in values.items()}
    out = dv.derive(m, rows, ["new150"])
    name = f"spread {dv.WRITTEN}"
    assert out[f"{name} | teacher students"] == pytest.approx(0.65)
    assert out[f"{name} | teacher students - untuned"] == pytest.approx(((0.66 - 0.70) + (0.64 - 0.60)) / 2)
    assert out[f"{name} | human-data students - untuned"] == pytest.approx(-0.20)
    assert out[f"{name} | second stage new150 - parent"] == pytest.approx(0.55 - 0.66)
    assert out[f"{name} | teacher students - human"] == pytest.approx(((0.66 - 0.50) + (0.64 - 0.40)) / 2)
    assert out[f"{name} | second stage new150 - human"] == pytest.approx(0.55 - 0.50)
    assert f"{name} | human-data students - human" not in out
    assert out[f"{name} | teachers"] == pytest.approx(0.40)
    assert f"{name} | teachers - untuned" not in out and f"{name} | untuned base - untuned" not in out
    assert f"spread {dv.REWRITTEN} | teachers" not in out
