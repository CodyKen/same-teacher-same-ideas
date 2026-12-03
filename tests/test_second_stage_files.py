"""Shared final file: a file shift that both bases take up is a file effect with carryover 1, shifts
that differ by base cancel, the bases are farther apart across the files than within one by exactly
S_file, and the readings follow the intervals. End to end, arms whose students write the ideas of their
own file show a file effect and are not closer without the shared file."""
import json

import numpy as np
import pytest

from sameteacher.analysis import second_stage_files as ssf
from tests.test_second_stage import configure, prepare_later

NOISE = 0.5
SEEDS = (0, 1)


def config():
    return {"stretch_students": {"persistence": {"bases": ["X", "Y"], "teachers": ["t_a", "t_b"], "seeds": list(SEEDS)}},
            ssf.SECTION: {"arms": ["same150", "new150"]}}


def toy_distance(mean_of):
    """Expected energy distance of two students from their mean embeddings: squared distance plus seed noise."""
    def d(first, second):
        gap = mean_of(first) - mean_of(second)
        return float(gap @ gap) + (NOISE if first != second else 0.0)
    return d


def unit(k, dim=12):
    v = np.zeros(dim)
    v[k] = 1.0
    return v


def means(file_shift):
    """Means keyed (base, source, seed): base and teacher terms, plus file_shift(base, file) after a later stage."""
    base = {"X": unit(0), "Y": 2 * unit(1)}
    teacher = {"t_a": unit(2), "t_b": unit(3)}

    def mean_of(key):
        z, source, _ = key
        s, _, label = source.partition(">")
        return base[z] + teacher[s] + (file_shift(z, label) if label else 0)
    return mean_of


def test_a_file_shift_both_bases_take_up_carries_over_fully():
    shift = {"same150": 3 * unit(4), "new150": unit(5)}
    m = ssf.columns_of(toy_distance(means(lambda z, f: shift[f])), config())
    out = ssf.derived(m)
    assert out["S_file"] == pytest.approx(10.0)
    assert out["T_file"] - out["N_file"] == pytest.approx(10.0) and out["carryover_file"] == pytest.approx(1.0)
    assert out["G_before"] == pytest.approx(5.0) and out["G_shared"] == pytest.approx(5.0)
    assert out["G_disjoint"] - out["G_shared"] == pytest.approx(out["S_file"])
    assert out["G_disjoint - G_before"] == pytest.approx(10.0)


def test_shifts_that_differ_by_base_cancel_and_a_closer_pair_is_measured():
    shift = {("X", "same150"): unit(4), ("X", "new150"): unit(5), ("Y", "same150"): unit(6), ("Y", "new150"): unit(7)}
    pull = {"X": unit(1) / 2, "Y": -unit(1) / 2}  # the base terms move from 5 apart to 2 apart

    def file_shift(z, f):
        return shift[(z, f)] + pull[z]

    out = ssf.derived(ssf.columns_of(toy_distance(means(file_shift)), config()))
    assert out["S_file"] == pytest.approx(0.0) and out["carryover_file"] == pytest.approx(0.0)
    assert out["N_file"] == pytest.approx(NOISE)
    assert out["G_before"] == pytest.approx(5.0)
    assert out["G_shared"] == pytest.approx(4.0) and out["G_disjoint"] == pytest.approx(4.0)
    assert out["G_disjoint - G_before"] == pytest.approx(-1.0)


def test_readings_follow_the_intervals():
    def summary(gap_high, s_low):
        return {"written G_disjoint - G_before": {"ci_high": gap_high}, "written S_file": {"ci_low": s_low}}
    assert ssf.readings(summary(-0.01, 0.001), "written") == {"closer": "CLOSER_WITHOUT_SHARED_FILE", "file": "FILE_EFFECT"}
    assert ssf.readings(summary(0.0, 0.0), "written") == {"closer": "NOT_CLOSER_WITHOUT_SHARED_FILE", "file": "NO_FILE_EFFECT_DETECTED"}


def test_students_that_write_their_own_files_ideas_show_a_file_effect(workspace):
    ws = workspace(separation=1.0)
    configure(ws)
    ws.cfg[ssf.SECTION].update({"embedder": "tfidf", "bootstrap": 300})
    ws.save_config()
    own = {"same150": "filea", "new150": "fileb"}

    def idea_of(label, teacher):
        return lambda rng: f"{own.get(label, 'human')}{rng.randrange(3)}"

    prepare_later(ws, idea_of)
    ws.run("sameteacher.core.lock", "--section", ssf.SECTION)
    ws.run("sameteacher.analysis.second_stage_files")
    out = json.loads((ws.run_dir / "results" / "main" / "stretch" / "second_stage_files.json").read_text())
    assert out["readings"]["written"] == {"closer": "NOT_CLOSER_WITHOUT_SHARED_FILE", "file": "FILE_EFFECT"}
    assert out["written S_file"]["ci_low"] > 0 and out["written carryover_file"]["estimate"] > 0.5
    assert out["written G_disjoint"]["estimate"] - out["written G_shared"]["estimate"] == pytest.approx(out["written S_file"]["estimate"])
    assert out["arms"] == ["same150", "new150"] and {"rewritten S_file / (G_before - G_shared)"} <= set(out)
