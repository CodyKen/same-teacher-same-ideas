"""Spread of each model's own answers to one prompt (descriptive and exploratory, no decision rule, so no lock).

Asks whether fine-tuning narrows the range of answers a single model gives, next to the cross-model
distances of the other analyses. On every prompt where all compared groups have min_pairs usable
rewrites, each group contributes its first min_pairs answers (by sample index) and their rewrites; the
teachers contribute their first min_pairs usable test answers, which have no rewrites. Every text is
cleaned and cut to one word budget per prompt, set over all groups, teachers and both stages, so length
does not enter. Per group and prompt:

  spread     mean pairwise Euclidean distance between the unit mpnet embeddings of its answers
             (the within-set term of the energy distance), as written and after rewriting
  distinct2  unique word bigrams over all word bigrams of its answers, as written

Groups are the untuned bases, the main-grid students, the human-data students, the second-stage
students of each later group (after600 and the arms of second_stage_students) and their main-grid
parents. Rows average a group's members; the change from the untuned base pairs each student with
the untuned base of its own family, the change from human data pairs it with the mean of the human-data
students on its base (same recipe, Dolly's human answers), and the change from the parent pairs each
second-stage student with the main-grid student it continues. Intervals bootstrap prompts with the settings of the
locked extra_analysis section.

Usage: python3 -m sameteacher.analysis.diversity
Result: runs/results/main/diversity/diversity.json
"""
import argparse
import re
from collections import defaultdict

import numpy as np

from sameteacher.analysis import extra_baselines as extra
from sameteacher.analysis import second_stage
from sameteacher.analysis.teacher_match import embed_for
from sameteacher.core.config import add_common_args, load_yaml, read_jsonl, write_json
from sameteacher.core.lock import verify_lock
from sameteacher.core.paths import MAIN, results_dir, teacher_samples_path
from sameteacher.core.text import clean, common_word_budget, first_words, is_answer
from sameteacher.data import extra_students, stretch_students
from sameteacher.data import second_stage as second_stage_data
from sameteacher.data.teacher_answers import group_name
from sameteacher.eval.stats import bootstrap_means, percentile_interval
from sameteacher.style_norm import main_retention as h2
from sameteacher.style_norm.pilot_retention import STAGES
from sameteacher.style_norm.rewrite_students import rewrites_path

WRITTEN, REWRITTEN = STAGES
UNTUNED, HUMAN, TEACHER = extra.UNTUNED, extra.HUMAN, "teacher"
WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


# ---------------------------------------------------------------- per-prompt measures

def spread(block: np.ndarray) -> float:
    """Mean pairwise Euclidean distance between unit rows, over ordered pairs of different rows."""
    n = len(block)
    if n < 2:
        raise ValueError("spread needs at least two answers")
    pairwise = np.sqrt(np.clip(2.0 - 2.0 * (block @ block.T), 0.0, None))
    return float(pairwise.sum()) / (n * (n - 1))


def distinct(texts: list[str], n: int = 2) -> float:
    """Unique word n-grams over all word n-grams, counted within each answer and pooled over answers."""
    grams = [tuple(words[i:i + n]) for t in texts for words in [WORD.findall(t.lower())] for i in range(len(words) - n + 1)]
    return len(set(grams)) / len(grams) if grams else float("nan")


# ---------------------------------------------------------------- groups and texts

def groups_of(run_dir, cfg) -> dict:
    """{(base, source, tag): (stage, student)}: untuned bases, main grid, human data, second stage."""
    groups = extra.family_groups(run_dir, cfg, "untuned") | extra.family_groups(run_dir, cfg, "human")
    return groups | second_stage.groups_of(run_dir, cfg)


def teacher_answers(run_dir, cfg, per_prompt: int) -> dict:
    """{teacher: {prompt: [first usable test answers by sample index]}}."""
    out = defaultdict(lambda: defaultdict(list))
    rows = sorted(read_jsonl(teacher_samples_path(run_dir, cfg["main_grid"]["test_split"])),
                  key=lambda r: (r["prompt_id"], r["sample_idx"]))
    for row in rows:
        teacher = group_name(row)
        if teacher in cfg["main_grid"]["teachers"] and is_answer(row["text"]) and len(out[teacher][row["prompt_id"]]) < per_prompt:
            out[teacher][row["prompt_id"]].append(row["text"])
    return out


def build_texts(pairs, teachers, prompts, keys, per_group: int, min_words: int) -> tuple[list[str], dict]:
    """The first per_group answers of every group and teacher, cleaned and cut to one budget per prompt.
    Index keys are (prompt, (stage, *group)) and (prompt, (written, "teacher", name))."""
    texts, index = [], {}
    for pid in prompts:
        groups = {(stage, *key): [clean(pair[s]) for pair in pairs[key][pid][:per_group]]
                  for s, stage in enumerate(STAGES) for key in keys}
        groups |= {(WRITTEN, TEACHER, t): [clean(a) for a in teachers[t][pid][:per_group]] for t in teachers}
        budget = common_word_budget(list(groups.values()), min_words)
        for key, values in groups.items():
            start = len(texts)
            texts.extend(first_words(t, budget) for t in values)
            index[(pid, key)] = list(range(start, len(texts)))
    return texts, index


def column(measure: str, stage: str, key: tuple) -> str:
    return f"{measure} {stage} " + ":".join(map(str, key))


# ---------------------------------------------------------------- rows

def row_members(keys: list[tuple], teachers: list[str], later: list[str]) -> dict:
    """{row label: member keys}; second-stage keys carry their later group after '>' in the source."""
    source = lambda k: k[1]
    rows = {"untuned base": [k for k in keys if source(k) == UNTUNED]}
    main = [k for k in keys if source(k) in teachers]
    rows["teacher students"] = main
    rows |= {f"teacher students {t}": [k for k in main if source(k) == t] for t in teachers}
    rows["human-data students"] = [k for k in keys if source(k) == HUMAN]
    parents = sorted({(k[0], k[1].split(">")[0], k[2]) for k in keys if ">" in source(k)})
    rows["second-stage parents"] = parents
    rows |= {f"second stage {g}": [k for k in keys if source(k).endswith(f">{g}")] for g in later}
    rows |= {f"teacher {t}": [(TEACHER, t)] for t in teachers}
    rows["teachers"] = [(TEACHER, t) for t in teachers]
    return {label: members for label, members in rows.items() if members}


def untuned_of(key: tuple) -> tuple:
    return (key[0], UNTUNED, 0)


def parent_of(key: tuple) -> tuple:
    return (key[0], key[1].split(">")[0], key[2])


def derive(m: dict, rows: dict, later: list[str]) -> dict:
    """Row means of every measure, and paired changes from the untuned base, from the human-data students
    of the same base (their mean over seeds) and from the parent."""
    out = {}
    humans = defaultdict(list)
    for k in rows.get("human-data students", []):
        humans[k[0]].append(k)
    for measure, stage in (("spread", WRITTEN), ("spread", REWRITTEN), ("distinct2", WRITTEN)):
        name = f"{measure} {stage}"

        def value(key):
            return m[column(measure, stage, key)]

        for label, members in rows.items():
            present = [k for k in members if column(measure, stage, k) in m]
            if not present:
                continue
            out[f"{name} | {label}"] = float(np.mean([value(k) for k in present]))
            if all(len(k) == 3 and k[1] != UNTUNED for k in present):
                out[f"{name} | {label} - untuned"] = float(np.mean([value(k) - value(untuned_of(k)) for k in present]))
            if all(len(k) == 3 and k[1] not in (UNTUNED, HUMAN) and humans[k[0]] for k in present):
                out[f"{name} | {label} - human"] = float(np.mean([value(k) - np.mean([value(h) for h in humans[k[0]]])
                                                                 for k in present]))
            if label.startswith("second stage ") and label.split()[-1] in later:
                out[f"{name} | {label} - parent"] = float(np.mean([value(k) - value(parent_of(k)) for k in present]))
    return out


def summarize(columns: dict, rows: dict, later: list[str], n_boot: int, seed: int, level: float) -> dict:
    point, draws = bootstrap_means({k: np.asarray(v) for k, v in columns.items()}, n_boot, seed)
    estimate, sampled = derive(point, rows, later), [derive(d, rows, later) for d in draws]
    return {k: dict(zip(("estimate", "ci_low", "ci_high"), (v, *percentile_interval([s[k] for s in sampled], level))))
            for k, v in estimate.items()}


# ---------------------------------------------------------------- analysis

def analyze(run_dir, cfg) -> dict:
    section, norm = cfg[extra.SECTION], cfg[h2.SECTION]
    groups = groups_of(run_dir, cfg)
    keys = list(groups)
    students = [(stage, name, key) for key, (stage, name) in groups.items()]
    sources = h2.select_student_sources(run_dir, students, norm["samples_per_cell"])
    files = [h2.rewrites_path(run_dir), *(rewrites_path(run_dir, w) for w in ("extra", "stretch", "second_stage"))]
    pairs, prompts = h2.matched_pairs(run_dir, keys, sources, norm["min_pairs"], [f for f in files if f.exists()])
    teacher_names = list(cfg["main_grid"]["teachers"])
    teachers = teacher_answers(run_dir, cfg, norm["min_pairs"])
    prompts = [p for p in prompts if all(len(teachers[t][p]) >= norm["min_pairs"] for t in teacher_names)]
    if not prompts:
        raise SystemExit("No prompt has enough usable answers and rewrites for every group.")
    texts, index = build_texts(pairs, {t: teachers[t] for t in teacher_names}, prompts, keys, norm["min_pairs"], norm["min_words"])
    matrix = np.asarray(embed_for(run_dir, texts, index, section["embedder"], "diversity",
                                  note="Rows are the diversity texts: first min_pairs answers per group, both stages, and the teachers' first min_pairs test answers, one word budget per prompt. Keys: prompt|stage|base|source|tag."),
                        dtype=np.float64)
    columns = defaultdict(list)
    for (_, key), rows in index.items():  # filled prompt by prompt, so every column is in prompt order
        stage, group = key[0], key[1:]
        columns[column("spread", stage, group)].append(spread(matrix[rows]))
        if stage == WRITTEN:
            columns[column("distinct2", stage, group)].append(distinct([texts[i] for i in rows]))
    later = second_stage.later_groups(cfg)
    rows = row_members(keys, teacher_names, later)
    return {
        "note": "within-model spread and distinct-2 of each group's own answers to one prompt; descriptive, no state",
        "embedder": section["embedder"],
        "rewriter": norm["rewriter"],
        "prompts_used": len(prompts),
        "answers_per_group": norm["min_pairs"],
        "rows": {label: ["|".join(map(str, k)) for k in members] for label, members in rows.items()},
        **summarize(columns, rows, later, section["bootstrap"], section["bootstrap_seed"], section["ci_level"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    for name in ("main_grid", h2.SECTION, extra_students.SECTION, extra.SECTION, stretch_students.SECTION,
                 second_stage_data.SECTION, second_stage.SECTION):
        verify_lock(cfg, args.run_dir, name)
    result = analyze(args.run_dir, cfg)
    path = results_dir(args.run_dir, MAIN, "diversity") / "diversity.json"
    write_json(path, result)
    for key, v in result.items():
        if isinstance(v, dict) and "ci_low" in v:
            print(f"{key:58s} {v['estimate']:+.4f} [{v['ci_low']:+.4f}, {v['ci_high']:+.4f}]")
    print(f"{result['prompts_used']} prompts, {result['answers_per_group']} answers per group -> {path}")


if __name__ == "__main__":
    main()
