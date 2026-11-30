"""Descriptive statistics of the word-budget cut: shortened answers, mid-sentence ends and kept words
are counted on student answers only, with the budget taken from every compared group."""
from sameteacher.analysis import cut_stats


def test_budget_stats_count_students_only_and_use_the_shared_budget():
    # budget = min(median 40, median 60) = 40 words
    groups = {"p": {
        ("X", "deepseek", 0): ["w " * 40, "w " * 40],
        ("X", "gemma", 0): ["Done here. " * 30, ("x " * 39) + "end. more words " * 10],
        ("teacher", "deepseek"): ["t " * 80, "t " * 80],
    }}
    out = cut_stats.budget_stats(groups, 30, ["deepseek", "gemma"])
    assert out["student_answers"] == 4
    assert out["shortened"] == 0.5
    # Both Gemma answers (60 and 69 words) are cut at a full stop: after "here." and after "end."
    assert out["mid_sentence_of_shortened"] == 0.0
    assert out["mean_share_of_words_kept"]["deepseek"] == 1.0
    assert abs(out["mean_share_of_words_kept"]["gemma"] - (40 / 60 + 40 / 69) / 2) < 1e-12


def test_a_cut_inside_a_sentence_counts_as_mid_sentence():
    groups = {"p": {("X", "deepseek", 0): ["a b c d e f g h. i j"] * 2 + ["a b c"] * 2,
                    ("X", "gemma", 0): ["one two three four five"] * 4}}
    out = cut_stats.budget_stats(groups, 3, ["deepseek", "gemma"])
    assert out["shortened"] == 2 / 8
    assert out["mid_sentence_of_shortened"] == 1.0
