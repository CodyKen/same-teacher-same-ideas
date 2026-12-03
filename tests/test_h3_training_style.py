"""Style of the H3 training answers: a direction's position is the share of the gap between the content
teacher's and the style teacher's own answers that its rewrites cross (self rewrites: toward the other
teacher), computed from per-prompt means with Figure 3's formula, which puts a mean beyond either end at that end."""
import pytest

from sameteacher.analysis import h3_training_style as ts

MEANS = {
    "length | own a": 40.0, "formatting | own a": 0.1,
    "length | own b": 60.0, "formatting | own b": 0.3,
    "length | a in b": 50.0, "formatting | a in b": 0.15,
    "length | b in a": 55.0, "formatting | b in a": 0.1,
    "length | a in a": 42.0, "formatting | a in a": 0.05,
    "length | b in b": 60.0, "formatting | b in b": 0.25,
}


def test_positions_are_the_share_of_the_gap_crossed():
    pos = ts.positions(MEANS, ["a", "b"])
    assert pos["a in b"] == pytest.approx({"length": 0.5, "formatting": 0.25})
    assert pos["b in a"] == pytest.approx({"length": 0.25, "formatting": 1.0})
    # Formatting of a in a (0.05) lies beyond a's own answers (0.1), away from b, so it sits at 0.
    assert pos["a in a"] == pytest.approx({"length": 0.1, "formatting": 0.0})
    assert pos["b in b"] == pytest.approx({"length": 0.0, "formatting": 0.25})
    assert pos["cross pooled"] == pytest.approx({"length": 0.375, "formatting": 0.625})


def test_position_is_zero_beyond_the_source_and_one_beyond_the_target():
    assert ts.position(5.0, source=10.0, target=20.0) == 0.0
    assert ts.position(25.0, source=10.0, target=20.0) == 1.0
    assert ts.position(14.0, source=20.0, target=10.0) == pytest.approx(0.6)


def test_columns_average_each_prompt_and_count_formatted_answers():
    cols = ts.columns({"own a": {"p": ["one two", "- item\n- item"], "q": ["three words here"]}}, ["p", "q"])
    assert list(cols["length | own a"]) == [3.0, 3.0]
    assert list(cols["formatting | own a"]) == [0.5, 0.0]


def test_summary_intervals_collapse_when_every_prompt_agrees():
    cols = {name: [value] * 5 for name, value in MEANS.items()}
    out = ts.summarize(cols, ["a", "b"], n_boot=50, seed=0, level=0.95)
    row = out["position"]["a in b"]["length"]
    assert row["estimate"] == pytest.approx(0.5) and row["ci_low"] == pytest.approx(0.5) and row["ci_high"] == pytest.approx(0.5)
    assert out["style"]["own a"] == {"mean_words": 40.0, "formatted_share": 0.1}
