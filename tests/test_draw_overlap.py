"""Two draws that give a prompt the same answer, ignoring case and spacing, count as a repeat, within a
teacher over every pair of its draws and between teachers over draws with the same index."""
from sameteacher.analysis import draw_overlap


def test_repeats_within_and_between_teachers_count_only_prompts_both_draws_answer():
    draws = {
        "t_a": [{"p1": "yes", "p2": "one"}, {"p1": "yes", "p2": "two", "p3": "x"}, {"p1": "no", "p2": "two"}],
        "t_b": [{"p1": "yes", "p2": "x"}, {"p1": "y", "p2": "z"}, {"p1": "no", "p2": "w"}],
    }
    out = draw_overlap.overlap(draws)
    t_a = out["within teacher"]["t_a"]
    # Pairs (0, 1) and (1, 2) repeat one of their two shared prompts; pair (0, 2) repeats none.
    assert t_a["pairs of draws"] == 3 and t_a["same answer"] == 2 / 6
    assert t_a["highest pair"] == 0.5 and t_a["lowest pair"] == 0.0
    assert out["within teacher"]["t_b"]["same answer"] == 0.0
    # Draw 0 agrees on p1 and draw 2 on p1.
    assert out["between teachers, same draw"] == {"t_a-t_b": 2 / 6}


def test_normalize_ignores_case_and_spacing():
    assert draw_overlap.normalize("  Yes,\n the  Answer ") == draw_overlap.normalize("yes, the answer")
