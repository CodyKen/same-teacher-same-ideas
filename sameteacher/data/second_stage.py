"""Run list for the second-stage robustness check: main-grid students that continue their adapter on
human answers for fewer steps than the persistence runs, on the same training prompts or on Dolly
prompts that the first stage never saw.

  same  the persistence human file: Dolly's human answer to each of the 4,938 training prompts
  new   Dolly's human answer to open-ended prompts outside the training prompts and not close to any

Writes runs/train_data/second_stage/{same,new}.jsonl and runs/train_data/manifest_second_stage.json,
which `sameteacher.train.run_extra --manifest second_stage` reads. The design is in the locked
`second_stage_students` section.

  python3 -m sameteacher.data.second_stage
"""
import argparse
import hashlib
import random
import shutil

import numpy as np

from sameteacher.core.config import add_common_args, load_yaml, read_jsonl, stable_seed, write_json, write_jsonl
from sameteacher.core.grid import main_cells
from sameteacher.core.lock import verify_lock
from sameteacher.core.paths import train_data_dir
from sameteacher.data import extra_students, stretch_students
from sameteacher.data.make_splits import normalize
from sameteacher.data.pilot_training_data import OPEN_ENDED
from sameteacher.eval.embed import embed_texts, rows_dense

SECTION = "second_stage_students"
STAGE = "second"
FILES = {"same": "same.jsonl", "new": "new.jsonl"}


def folder(run_dir):
    return train_data_dir(run_dir) / "second_stage"


def manifest_path(run_dir):
    return train_data_dir(run_dir) / "manifest_second_stage.json"


def student_name(base, teacher, seed, arm) -> str:
    return f"{base}__{teacher}__s{seed}__then_{arm}"


def unit(vectors) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=float)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)


def new_prompt_rows(run_dir, cfg, dolly_rows) -> tuple[list[dict], dict]:
    """Dolly's open-ended prompts that are neither training prompts nor close to one, with their
    human answers, in the locked order."""
    section = cfg[SECTION]
    training = extra_students.training_prompts(run_dir, cfg["main_grid"])
    training_keys = {normalize(p) for p in training}
    seen, candidates, exact = set(), [], 0
    for row in dolly_rows:
        text = row["instruction"].strip()
        key = normalize(text)
        if row.get("context") or row.get("category") not in OPEN_ENDED or key in seen:
            continue
        seen.add(key)
        if key in training_keys:
            exact += 1
            continue
        candidates.append({"key": key, "prompt": text, "response": row["response"].strip()})
    texts = [c["prompt"] for c in candidates] + training
    vectors = unit(rows_dense(embed_texts(texts, section["prompt_embedder"]), list(range(len(texts)))))
    nearest = (vectors[: len(candidates)] @ vectors[len(candidates):].T).max(axis=1)
    kept = [c for c, cosine in zip(candidates, nearest) if cosine < section["max_train_cosine"]]
    kept.sort(key=lambda c: stable_seed("dolly", c["key"]))
    random.Random(section["new_prompts_seed"]).shuffle(kept)
    kept_cosines = nearest[nearest < section["max_train_cosine"]]
    stats = {
        "open-ended prompts": len(seen),
        "training prompts among them": exact,
        "close to a training prompt": len(candidates) - len(kept),
        "kept": len(kept),
        "nearest training cosine of the kept, median": float(np.median(kept_cosines)) if len(kept) else None,
        "response words of the kept, median": float(np.median([len(c["response"].split()) for c in kept])) if kept else None,
        "empty responses among the kept": sum(not c["response"] for c in kept),
    }
    return [{"prompt": c["prompt"], "response": c["response"]} for c in kept], stats


def sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(run_dir, cfg, dolly_rows) -> dict:
    main_cfg, section = cfg["main_grid"], cfg[SECTION]
    out = folder(run_dir)
    out.mkdir(parents=True, exist_ok=True)
    human = extra_students.extra_dir(run_dir) / stretch_students.HUMAN_FILE
    if not human.exists():
        raise SystemExit(f"{human} is missing; build the extra_students files first.")
    shutil.copyfile(human, out / FILES["same"])
    new_rows, stats = new_prompt_rows(run_dir, cfg, dolly_rows)
    write_jsonl(out / FILES["new"], new_rows)
    sizes = {data: len(read_jsonl(out / name)) for data, name in FILES.items()}

    per_step = main_cfg["batch_size"] * main_cfg["grad_accum"]
    for arm, spec in section["arms"].items():
        if spec["data"] == "new" and spec["max_steps"] * per_step > sizes["new"]:
            raise SystemExit(f"{arm} draws {spec['max_steps'] * per_step} examples, more than the {sizes['new']} new-prompt rows.")

    parents = {(c["base"], c["teacher"], c["seed"]): c for c in main_cells(main_cfg)}
    spec = cfg[stretch_students.SECTION]["persistence"]
    runs = []
    for arm, arm_spec in section["arms"].items():
        for base in spec["bases"]:
            for teacher in spec["teachers"]:
                for seed in spec["seeds"]:
                    parent = parents[(base, teacher, seed)]
                    runs.append({"student": student_name(base, teacher, seed, arm), "stage": STAGE, "arm": arm, "base": base,
                                 "model": parent["model"], "teacher": teacher, "seed": seed, "init_adapter": parent["student"],
                                 "train_file": FILES[arm_spec["data"]], "examples": sizes[arm_spec["data"]],
                                 "max_steps": arm_spec["max_steps"]})
    manifest = {"section": SECTION, "runs": runs, "new_prompts": stats,
                "sha256": {data: sha256(out / name) for data, name in FILES.items()}}
    write_json(manifest_path(run_dir), manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    parser.add_argument("--input-jsonl", help="Local copy of Dolly, for tests")
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    for name in ("main_grid", extra_students.SECTION, stretch_students.SECTION, SECTION):
        verify_lock(cfg, args.run_dir, name)
    manifest = build(args.run_dir, cfg, extra_students.load_dolly(args.input_jsonl))
    print(manifest["new_prompts"])
    for arm in cfg[SECTION]["arms"]:
        print(arm, sum(r["arm"] == arm for r in manifest["runs"]), "runs")
    print(manifest_path(args.run_dir))


if __name__ == "__main__":
    main()
