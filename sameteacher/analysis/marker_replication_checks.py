"""Exploratory checks of the absent class of the cross-fitted word preferences (readings defined after the
main_marker_replication result, no decision rule, so no lock).

The absent class holds the selections whose stem the teacher's own test answers to the prompt do not favor
(v <= 0). Two readings test whether it comes from teacher preferences that the locked design misses:

  never / used   the absent selections split by whether any of the teacher's own test answers to the prompt
                 uses the stem; with 30 answers, a stem the teacher favors is unlikely to appear in none
  masked         the selection repeated with the HABIT_TOP_K most typical stems of every teacher masked (the
                 locked mask has 100), so that teacher habits below that rank cannot fill the absent class

Answers, stems, thresholds and bootstrap settings are those of the locked section.

Usage: python3 -m sameteacher.analysis.marker_replication_checks
Result: runs/results/main/marker_replication/checks.json
"""
import argparse
from collections import defaultdict

import numpy as np

from sameteacher.analysis import main_shared_teacher as h1
from sameteacher.analysis import marker_replication as mr
from sameteacher.core.config import add_common_args, load_yaml, read_jsonl, write_json
from sameteacher.core.lock import verify_lock
from sameteacher.core.paths import MAIN, prompts_path, results_dir
from sameteacher.eval.stats import bootstrap_means, percentile_interval

HABIT_TOP_K = 1000
SUBSETS = ("absent", "absent never", "absent used", "masked all", "masked absent")


def teacher_uses(groups: dict, record: dict) -> bool:
    """Whether any of the teacher's own test answers to the prompt uses the record's stem."""
    count, _ = groups[(mr.TEACHER, record["teacher"])]
    return count[record["stem"]] > 0


def subsets(groups: dict, primary: list[dict], masked: list[dict]) -> dict:
    """The selections of one prompt in each checked subset."""
    absent = [r for r in primary if r["class"] == "absent"]
    return {"absent": absent,
            "absent never": [r for r in absent if not teacher_uses(groups, r)],
            "absent used": [r for r in absent if teacher_uses(groups, r)],
            "masked all": masked,
            "masked absent": [r for r in masked if r["class"] == "absent"]}


def columns(parts: dict) -> dict:
    """Per-prompt sums and counts of the held-out difference; every mean is a ratio of column means."""
    out = {}
    for name in SUBSETS:
        rows = parts[name]
        out[f"sum {name}"] = float(sum(r["d_test"] for r in rows))
        out[f"n {name}"] = float(len(rows))
    return out


def derive(m: dict) -> dict:
    def ratio(a, b):
        return m[a] / m[b] if m[b] > 0 else float("nan")
    out = {f"mean d_test {name}": ratio(f"sum {name}", f"n {name}") for name in SUBSETS}
    out["share never of absent"] = ratio("n absent never", "n absent")
    out["share absent of masked"] = ratio("n masked absent", "n masked all")
    return out


def summarize(cols: dict, section: dict) -> dict:
    point, draws = bootstrap_means({k: np.asarray(v) for k, v in cols.items()}, section["bootstrap"], section["bootstrap_seed"])
    estimate, sampled = derive(point), [derive(d) for d in draws]
    return {k: dict(zip(("estimate", "ci_low", "ci_high"), (v, *percentile_interval([s[k] for s in sampled], section["ci_level"]))))
            for k, v in estimate.items()}


def analyze(run_dir, cfg) -> dict:
    section, main = cfg[mr.SECTION], cfg["main_grid"]
    bases, teachers = list(main["bases"]), list(main["teachers"])
    stems = mr.Stems(section)
    texts, index, prompts, _ = h1.build_texts(run_dir, cfg)
    sets = [stems(t) for t in texts]
    keys_of = defaultdict(dict)
    for (pid, key), rows in index.items():
        keys_of[pid][key] = [sets[i] for i in rows]
    by_prompt = {pid: mr.group_counts(keys_of[pid], bases, teachers) for pid in prompts}
    prompt_text = {r["prompt_id"]: r["prompt"] for r in read_jsonl(prompts_path(run_dir, main["test_split"]))}
    prompt_masks = {pid: set(stems(prompt_text[pid])) for pid in prompts}
    counts, _ = mr.training_counts(run_dir, cfg, stems)

    selected = {}
    for k in (section["habit_top_k"], HABIT_TOP_K):
        habit = mr.habits(counts, k, section["habit_prior"])
        selected[k] = mr.run_selection(by_prompt, prompt_masks, set().union(*habit.values()), prompts, bases, teachers, section)
    cols = defaultdict(list)
    totals = defaultdict(int)
    for pid in prompts:
        parts = subsets(by_prompt[pid], selected[section["habit_top_k"]][pid], selected[HABIT_TOP_K][pid])
        for name, value in columns(parts).items():
            cols[name].append(value)
        for name in SUBSETS:
            totals[name] += len(parts[name])
    return {"note": "exploratory checks of the absent class of main_marker_replication; no decision rule",
            "prompts": len(prompts), "habit_top_k_locked": section["habit_top_k"], "habit_top_k_check": HABIT_TOP_K,
            "selections": dict(totals),
            "prompts_with_masked_selection": int(sum(bool(selected[HABIT_TOP_K][p]) for p in prompts)),
            **summarize(cols, section)}


def main() -> None:
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    for name in ("main_grid", h1.SECTION, mr.SECTION):
        verify_lock(cfg, args.run_dir, name)
    result = analyze(args.run_dir, cfg)
    path = results_dir(args.run_dir, MAIN, "marker_replication") / "checks.json"
    write_json(path, result)
    print(f"selections {result['selections']}")
    for key, v in result.items():
        if isinstance(v, dict) and "ci_low" in v:
            print(f"{key:32s} {v['estimate']:+.4f} [{v['ci_low']:+.4f}, {v['ci_high']:+.4f}]")
    print(f"-> {path}")


if __name__ == "__main__":
    main()
