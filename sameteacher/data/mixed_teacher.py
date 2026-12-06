"""Run list for the mixed-teacher students: bases trained on one fixed mixture of the three teachers.

The main-grid training prompts are split into equal blocks, one per teacher, in a fixed shuffled order.
Each mixed student trains on its own draw: for every prompt, the answer of the prompt's teacher in that
draw. The draws are ones that no compared student trains on. The design is in the locked
`mixed_teacher_students` section.

Writes runs/train_data/mixed_teacher/<student>.jsonl, runs/train_data/mixed_teacher/assignment.json and
runs/train_data/manifest_mixed_teacher.json, which `sameteacher.train.run_extra --manifest mixed_teacher`
reads.

  python3 -m sameteacher.data.mixed_teacher
"""
import argparse
import random
from collections import Counter

from sameteacher.core.config import add_common_args, load_yaml, read_jsonl, stable_seed, write_json, write_jsonl
from sameteacher.core.lock import verify_lock
from sameteacher.core.paths import train_data_dir, train_file
from sameteacher.data import extra_students
from sameteacher.data.stretch_students import sha256

SECTION = "mixed_teacher_students"
STAGE = "mixed"
SOURCE = "mixed"


def folder(run_dir):
    return train_data_dir(run_dir) / "mixed_teacher"


def manifest_path(run_dir):
    return train_data_dir(run_dir) / "manifest_mixed_teacher.json"


def student_name(base, seed) -> str:
    return f"{base}__{SOURCE}__s{seed}"


def assignment(prompts: list[str], teachers: list[str], seed: int) -> dict:
    """{prompt: teacher}: equal blocks of a fixed shuffled order, block k to teachers[k]."""
    if len(prompts) % len(teachers):
        raise SystemExit(f"{len(prompts)} prompts do not split into {len(teachers)} equal blocks.")
    order = sorted(prompts, key=lambda p: stable_seed("mixed", p))
    random.Random(seed).shuffle(order)
    size = len(order) // len(teachers)
    return {p: teachers[i // size] for i, p in enumerate(order)}


def mixed_rows(run_dir, prompts: list[str], assigned: dict, draw: int) -> tuple[list[dict], list[str]]:
    """The answer of each prompt's teacher in one draw, in training-prompt order, and the prompts left out."""
    answers = {t: {r["prompt"]: r["response"] for r in read_jsonl(train_file(run_dir, t, draw))} for t in set(assigned.values())}
    rows, missing = [], []
    for p in prompts:
        response = answers[assigned[p]].get(p)
        if response is None:
            missing.append(p)
        else:
            rows.append({"prompt": p, "response": response, "teacher": assigned[p]})
    return rows, missing


def build(run_dir, cfg) -> dict:
    main_cfg, section = cfg["main_grid"], cfg[SECTION]
    draws = [d for base in section["bases"] for d in section["draws"][base]]
    if len(draws) != len(set(draws)):
        raise SystemExit(f"two mixed students share a draw: {section['draws']}")
    out = folder(run_dir)
    out.mkdir(parents=True, exist_ok=True)
    prompts = extra_students.training_prompts(run_dir, main_cfg)
    assigned = assignment(prompts, section["teachers"], section["partition_seed"])
    write_json(out / "assignment.json", {"partition_seed": section["partition_seed"], "teachers": dict(Counter(assigned.values())),
                                         "assignment": assigned})
    runs = []
    for base in section["bases"]:
        for position, seed in enumerate(section["seeds"]):
            draw = section["draws"][base][position]
            student = student_name(base, seed)
            rows, missing = mixed_rows(run_dir, prompts, assigned, draw)
            write_jsonl(out / f"{student}.jsonl", rows)
            runs.append({"student": student, "stage": STAGE, "base": base, "model": main_cfg["bases"][base], "teacher": SOURCE,
                         "seed": seed, "draw": draw, "train_file": f"{student}.jsonl", "examples": len(rows),
                         "per_teacher": dict(Counter(r["teacher"] for r in rows)), "left_out": len(missing)})
    manifest = {"section": SECTION, "prompts": len(prompts), "runs": runs,
                "sha256": {r["student"]: sha256(out / r["train_file"]) for r in runs}}
    write_json(manifest_path(run_dir), manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    for name in ("main_grid", SECTION):
        verify_lock(cfg, args.run_dir, name)
    manifest = build(args.run_dir, cfg)
    for run in manifest["runs"]:
        print(run["student"], "draw", run["draw"], run["examples"], "examples", run["per_teacher"], "left out", run["left_out"])
    print(manifest_path(args.run_dir))


if __name__ == "__main__":
    main()
