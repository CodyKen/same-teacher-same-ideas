"""Second-stage robustness: the new-prompt file keeps Dolly's open-ended prompts that are neither
training prompts nor close to one, in a fixed order, and refuses an arm that would repeat them; the
run list continues the persistence parents for each arm's own steps; and the analysis reads a later
stage that removes the teacher's ideas as erased and one that keeps them as surviving."""
import json

import pytest

from sameteacher.core.config import read_jsonl, write_jsonl
from sameteacher.core.grid import main_cells
from sameteacher.data import second_stage
from sameteacher.data.stretch_students import persist_name
from sameteacher.train import run_extra
from tests.test_extra_baselines import prepare, write_main, write_student
from tests.test_stretch import human_runs

TRAINING = ["Name three uses of a brick in a garden", "Describe a quiet morning at the lake", "Why do cats purr when happy",
            "Plan a weekend trip to the mountains", "List ways to save water at home"]
NEW = [f"Invent a recipe with ingredient{i} and spice{i}" for i in range(20)]


def configure(ws, arms=None):
    prepare(ws)
    ws.cfg["stretch_students"]["persistence"].update({"bases": ["X", "Y"], "teachers": ["t_a", "t_b"], "seeds": [0, 1]})
    ws.cfg["stretch_analysis"].update({"embedder": "tfidf", "bootstrap": 300})
    ws.cfg["second_stage_students"].update({"prompt_embedder": "tfidf"})
    if arms:
        ws.cfg["second_stage_students"]["arms"] = arms
    ws.cfg["second_stage_analysis"].update({"embedder": "tfidf", "bootstrap": 300})
    ws.save_config()


def dolly_rows():
    rows = [{"instruction": p, "context": "", "category": "open_qa", "response": f"human answer to {p}"} for p in TRAINING]
    rows.append({"instruction": TRAINING[0] + "?", "context": "", "category": "brainstorming", "response": "close to training"})
    rows += [{"instruction": p, "context": "", "category": "creative_writing", "response": f"answer {i}"} for i, p in enumerate(NEW)]
    rows.append({"instruction": NEW[3], "context": "", "category": "open_qa", "response": "a second row for the same prompt"})
    rows.append({"instruction": "Summarize the passage about owls", "context": "Owls hunt at night.", "category": "general_qa", "response": "x"})
    rows.append({"instruction": "Is a whale a fish", "context": "", "category": "classification", "response": "No."})
    return rows


def write_training(ws):
    for cell in main_cells(ws.cfg["main_grid"]):
        write_jsonl(ws.run_dir / "train_data" / f"{cell['teacher']}_rep{cell['rep']}.jsonl",
                    [{"prompt": p, "response": f"{cell['teacher']} answer"} for p in TRAINING])
    human = [{"prompt": p, "response": f"human answer to {p}"} for p in TRAINING]
    write_jsonl(ws.run_dir / "train_data" / "extra" / "human.jsonl", human)
    return human


def test_new_prompts_exclude_training_and_close_prompts_and_runs_continue_the_parents(workspace):
    ws = workspace(separation=1.0)
    configure(ws, arms={"same150": {"data": "same", "max_steps": 3}, "new150": {"data": "new", "max_steps": 1},
                        "new50": {"data": "new", "max_steps": 1}})
    human = write_training(ws)
    manifest = second_stage.build(ws.run_dir, ws.cfg, dolly_rows())
    new = read_jsonl(ws.run_dir / "train_data" / "second_stage" / "new.jsonl")
    assert sorted(r["prompt"] for r in new) == sorted(NEW)
    assert next(r["response"] for r in new if r["prompt"] == NEW[3]) == "answer 3"
    assert read_jsonl(ws.run_dir / "train_data" / "second_stage" / "same.jsonl") == human
    stats = manifest["new_prompts"]
    assert stats["training prompts among them"] == 5 and stats["close to a training prompt"] == 1 and stats["kept"] == 20
    # The order is fixed by the locked seed, not by Dolly's row order (the repeated prompt stays second).
    rows = dolly_rows()
    repeat = next(r for r in rows if r["response"] == "a second row for the same prompt")
    again = second_stage.build(ws.run_dir, ws.cfg, [r for r in reversed(rows) if r is not repeat] + [repeat])
    assert read_jsonl(ws.run_dir / "train_data" / "second_stage" / "new.jsonl") == new
    assert again["sha256"] == manifest["sha256"]

    runs = manifest["runs"]
    assert len(runs) == 3 * 8 and {r["stage"] for r in runs} == {"second"}
    assert {r["arm"]: (r["train_file"], r["max_steps"]) for r in runs} == {
        "same150": ("same.jsonl", 3), "new150": ("new.jsonl", 1), "new50": ("new.jsonl", 1)}
    assert {r["init_adapter"] for r in runs} == {f"{b}__{t}__s{s}" for b in ("X", "Y") for t in ("t_a", "t_b") for s in (0, 1)}
    assert all(r["student"] == f"{r['init_adapter']}__then_{r['arm']}" for r in runs)

    # An arm on the new prompts that would draw more examples than the file holds is refused.
    ws.cfg["second_stage_students"]["arms"]["new150"]["max_steps"] = 2
    with pytest.raises(SystemExit):
        second_stage.build(ws.run_dir, ws.cfg, dolly_rows())


def test_training_uses_the_runs_own_steps(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(run_extra, "call", lambda module, *args: calls.append(list(args)))
    (tmp_path / "models" / "X__t_a__s0" / "adapter").mkdir(parents=True)
    main_cfg = {"max_steps": 600, "batch_size": 4, "grad_accum": 4, "learning_rate": 2e-4, "lora_r": 16, "lora_alpha": 32, "max_length": 512}
    run = {"student": "X__t_a__s0__then_new50", "model": "m", "seed": 0, "train_file": "new.jsonl", "init_adapter": "X__t_a__s0"}
    run_extra.train(dict(run, max_steps=50), tmp_path, main_cfg, tmp_path)
    run_extra.train(dict(run, student="X__t_a__s0__then_human"), tmp_path, main_cfg, tmp_path)
    steps = [args[args.index("--max-steps") + 1] for args in calls]
    assert steps == [50, 600]
    assert calls[0][calls[0].index("--init-adapter") + 1] == tmp_path / "models" / "X__t_a__s0" / "adapter"


def prepare_later(ws, idea_of):
    """Writes the persistence and second-stage students, idea_of(label, teacher) -> (rng -> idea), their
    manifests and locks, and rewrites every student. Parents write their teacher's ideas."""
    write_main(ws, lambda base, teacher, rng: f"{teacher}{rng.randrange(3)}")
    persist, second = [], []
    for base in ("X", "Y"):
        for teacher in ("t_a", "t_b"):
            for seed in (0, 1):
                name = persist_name(base, teacher, seed)
                persist.append({"student": name, "stage": "persist", "base": base, "teacher": teacher, "seed": seed})
                write_student(ws, "persist", name, idea_of("after600", teacher))
                for arm in ws.cfg["second_stage_students"]["arms"]:
                    name = second_stage.student_name(base, teacher, seed, arm)
                    second.append({"student": name, "stage": "second", "arm": arm, "base": base, "teacher": teacher, "seed": seed})
                    write_student(ws, "second", name, idea_of(arm, teacher))
    folder = ws.run_dir / "train_data"
    folder.mkdir(parents=True, exist_ok=True)
    for name, section, runs in (("extra", "extra_students", human_runs(ws)), ("stretch", "stretch_students", persist),
                                ("second_stage", "second_stage_students", second)):
        (folder / f"manifest_{name}.json").write_text(json.dumps({"section": section, "runs": runs}))
    for name in ("main_grid", "main_style_norm", "extra_students", "extra_analysis", "stretch_students", "stretch_analysis",
                 "second_stage_students", "second_stage_analysis"):
        ws.run("sameteacher.core.lock", "--section", name)
    ws.run("sameteacher.style_norm.main_retention", "--max-usd", "5")
    for which in ("extra", "stretch", "second_stage"):
        ws.run("sameteacher.style_norm.rewrite_students", which, "--max-usd", "5")


def test_a_stage_that_removes_the_teachers_ideas_is_erased_and_one_that_keeps_them_survives(workspace):
    ws = workspace(separation=1.0)
    configure(ws)
    keep = {"after600": 0.0, "same150": 0.0, "new150": 0.95, "new50": 0.95}

    def idea_of(label, teacher):
        return lambda rng: f"{teacher}{rng.randrange(3)}" if rng.random() < keep[label] else f"human{rng.randrange(3)}"

    prepare_later(ws, idea_of)
    ws.run("sameteacher.analysis.second_stage")
    out = json.loads((ws.run_dir / "results" / "main" / "stretch" / "second_stage.json").read_text())

    assert out["readings"]["after600"] == {"written": "ERASED", "rewritten": "ERASED"}
    assert out["readings"]["same150"]["written"] == "ERASED"
    assert out["readings"]["new150"]["written"] == "SURVIVES" and out["readings"]["new50"]["written"] == "SURVIVES"
    assert out["written S before"]["ci_low"] > 0
    assert out["written P same150 - new150"]["ci_high"] < 0
    assert out["written H after600 / before"]["ci_high"] < 1
    assert {"written T new50 / before", "rewritten G new150 - human", "R before", "written P after600 - same150"} <= set(out)
    assert len(out["students"]) == 8 + 8 + 24 + 4
