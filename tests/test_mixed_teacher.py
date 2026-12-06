"""Mixed-teacher students: the prompt assignment gives every teacher an equal block in a fixed order, a
student's file takes each prompt's answer from its assigned teacher's draw and leaves out prompts that
draw lacks, and the analysis removes seed noise from H, scores the share of the gap a mixture closes,
and reads its intervals with the locked thresholds."""
import random

import pytest

from sameteacher.analysis import mixed_teacher as analysis
from sameteacher.core.config import write_jsonl
from sameteacher.data import mixed_teacher

TEACHERS = ["t_a", "t_b", "t_c"]


def test_assignment_is_balanced_and_does_not_depend_on_input_order():
    prompts = [f"prompt {i}" for i in range(30)]
    first = mixed_teacher.assignment(prompts, TEACHERS, seed=7)
    shuffled = prompts[:]
    random.Random(1).shuffle(shuffled)
    assert mixed_teacher.assignment(shuffled, TEACHERS, seed=7) == first
    assert sorted(first.values()) == sorted(TEACHERS * 10)
    assert mixed_teacher.assignment(prompts, TEACHERS, seed=8) != first
    with pytest.raises(SystemExit):
        mixed_teacher.assignment(prompts[:29], TEACHERS, seed=7)


def test_rows_take_the_assigned_teacher_and_leave_out_missing_answers(tmp_path):
    prompts = ["p0", "p1", "p2", "p3", "p4", "p5"]
    assigned = dict(zip(prompts, TEACHERS * 2))
    for t in TEACHERS:
        write_jsonl(tmp_path / "train_data" / f"{t}_rep4.jsonl",
                    [{"prompt": p, "response": f"{t} on {p}"} for p in prompts if not (t == "t_b" and p == "p4")])
    rows, missing = mixed_teacher.mixed_rows(tmp_path, prompts, assigned, draw=4)
    assert missing == ["p4"]
    assert [r["prompt"] for r in rows] == ["p0", "p1", "p2", "p3", "p5"]
    assert all(r["response"] == f"{assigned[r['prompt']]} on {r['prompt']}" for r in rows)


def test_readings_use_the_locked_threshold():
    value = lambda low, high: {"estimate": (low + high) / 2, "ci_low": low, "ci_high": high}
    assert analysis.toward(value(0.05, 0.2), 0.5) == "STAYS_WITH_TEACHERS"
    assert analysis.toward(value(0.5, 0.9), 0.5) == "MOVES_TOWARD_HUMANS"
    assert analysis.toward(value(0.3, 0.6), 0.5) == "PARTWAY"
    assert analysis.bases_reading(value(-0.02, -0.001)) == "CLOSER"
    assert analysis.bases_reading(value(0.001, 0.02)) == "FARTHER"
    assert analysis.bases_reading(value(-0.01, 0.01)) == "NOT_DIFFERENT"


def test_mixture_that_closes_a_fifth_of_the_gap_scores_one_fifth():
    cfg = {"mixed_teacher_students": {"teachers": TEACHERS, "bases": ["X", "Y"], "seeds": [0, 1]},
           "stretch_students": {"persistence": {"teachers": ["t_a"]}},
           "second_stage_students": {"arms": {}}}
    m = {"N human": 0.02, "cross human": 0.05, "spread human": 0.9, "U": 0.08, "spread untuned": 0.85}
    for f in [*TEACHERS, "mixed", "virtual", "t_a>after600"]:
        m |= {f"N {f}": 0.01, f"cross {f}": 0.07, f"spread {f}": 0.7, f"H raw {f}": 0.115}
    m |= {"H raw mixed": 0.095, "spread mixed": 0.74, "cross mixed": 0.06}
    for f in ("mixed", "virtual"):
        m |= {f"M raw {f} {t}": 0.03 for t in TEACHERS}
    out = analysis.derived(m, cfg, with_mixed=True)
    assert out["H single"] == pytest.approx(0.1)           # 0.115 - (0.01 + 0.02) / 2
    assert out["c_H mixed"] == pytest.approx(0.2)          # H mixed 0.08
    assert out["c_spread mixed"] == pytest.approx(0.2)     # 0.04 of a 0.2 gap
    assert out["G mixed - single"] == pytest.approx(-0.01)
    assert out["U - G human"] == pytest.approx(0.05)
    assert out["M mixed t_a"] == pytest.approx(0.02)
