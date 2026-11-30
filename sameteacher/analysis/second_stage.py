"""How far the erasure of the shared-teacher effect by a second stage depends on that stage.

Compares, in one analysis, the eight main-grid parents (before), the eight persistence students
(after600: the same 4,938 prompts for 600 steps), the arms of second_stage_students (same150, new150,
new50) and the human-data students on the same bases. Answers, rewrites, word budgets and prompts are
handled as in `stretch` persistence; the quantities and readings are defined in the locked
`second_stage_analysis` section.

Groups are keyed (base, source, seed): parents (base, teacher, seed), later students
(base, "teacher>group", seed), human-data students (base, "human", seed).

  python3 -m sameteacher.analysis.second_stage  ->  runs/results/main/stretch/second_stage.json
"""
import argparse
import itertools
from collections import defaultdict

import numpy as np

from sameteacher.analysis.extra_baselines import family_texts, mean
from sameteacher.analysis.main_shared_teacher import prompt_table
from sameteacher.analysis.stretch import HUMAN, style
from sameteacher.analysis.teacher_match import embed_for
from sameteacher.core.config import add_common_args, load_yaml, read_json, write_json
from sameteacher.core.grid import main_cells
from sameteacher.core.lock import verify_lock
from sameteacher.core.paths import MAIN, results_dir
from sameteacher.core.text import clean
from sameteacher.data import extra_students, second_stage, stretch_students
from sameteacher.eval.embed import rows_dense
from sameteacher.eval.stats import bootstrap_means, percentile_interval
from sameteacher.style_norm import main_retention as h2
from sameteacher.style_norm.pilot_retention import STAGES, source_hits
from sameteacher.style_norm.rewrite_students import rewrites_path

SECTION = "second_stage_analysis"
BEFORE, AFTER600 = "before", "after600"
WRITTEN, REWRITTEN = STAGES
# (name, minuend, subtrahend) of each contrast of P.
CONTRASTS = [("P same150 - new150", "same150", "new150"), ("P new150 - new50", "new150", "new50"),
             ("P after600 - same150", AFTER600, "same150")]


def later_groups(cfg) -> list[str]:
    return [AFTER600, *cfg[second_stage.SECTION]["arms"]]


def tag(label: str) -> str:
    return "" if label == BEFORE else f">{label}"


def groups_of(run_dir, cfg) -> dict:
    """{(base, source, seed): (stage, student name)} for every compared student."""
    spec = cfg[stretch_students.SECTION]["persistence"]
    wanted = lambda c: c["base"] in spec["bases"] and c["teacher"] in spec["teachers"] and c["seed"] in spec["seeds"]
    groups = {(c["base"], c["teacher"], c["seed"]): (MAIN, c["student"]) for c in main_cells(cfg["main_grid"]) if wanted(c)}
    for r in read_json(stretch_students.manifest_path(run_dir))["runs"]:
        if r["stage"] == "persist":
            groups[(r["base"], r["teacher"] + tag(AFTER600), r["seed"])] = (r["stage"], r["student"])
    for r in read_json(second_stage.manifest_path(run_dir))["runs"]:
        groups[(r["base"], r["teacher"] + tag(r["arm"]), r["seed"])] = (r["stage"], r["student"])
    groups |= {(b, HUMAN, s): ("human", extra_students.human_name(b, s)) for b in spec["bases"] for s in spec["seeds"]}
    return groups


def pairs_of(run_dir, cfg, groups) -> tuple[dict, list[str]]:
    section = cfg[h2.SECTION]
    students = [(stage, name, key) for key, (stage, name) in groups.items()]
    sources = h2.select_student_sources(run_dir, students, section["samples_per_cell"])
    files = [h2.rewrites_path(run_dir), *(rewrites_path(run_dir, which) for which in ("extra", "stretch", "second_stage"))]
    return h2.matched_pairs(run_dir, list(groups), sources, section["min_pairs"], [f for f in files if f.exists()])


def columns_of(d, cfg) -> dict:
    """Per-prompt distances behind S, T, N, G and H of every group."""
    spec = cfg[stretch_students.SECTION]["persistence"]
    (x, y), (a, b), seeds = spec["bases"], spec["teachers"], spec["seeds"]
    out = {}
    for label in (BEFORE, *later_groups(cfg)):
        t = tag(label)

        def cross(p, q, t=t):
            return mean((d((x, p + t, i), (y, q + t, j)) + d((y, p + t, i), (x, q + t, j))) / 2 for i in seeds for j in seeds)

        out[f"cross ab {label}"] = (cross(a, b) + cross(b, a)) / 2
        out[f"cross same {label}"] = (cross(a, a) + cross(b, b)) / 2
        out[f"T {label}"] = mean(d((z, a + t, i), (z, b + t, j)) for z in (x, y) for i in seeds for j in seeds)
        out[f"N {label}"] = mean(d((z, s + t, i), (z, s + t, j)) for z in (x, y) for s in (a, b) for i, j in itertools.combinations(seeds, 2))
        out[f"H {label}"] = mean(d((z, s + t, i), (z, HUMAN, j)) for z in (x, y) for s in (a, b) for i in seeds for j in seeds)
    out["cross human"] = mean(d((x, HUMAN, i), (y, HUMAN, j)) for i in seeds for j in seeds)
    out["N human"] = mean(d((z, HUMAN, i), (z, HUMAN, j)) for z in (x, y) for i, j in itertools.combinations(seeds, 2))
    return out


def derived(m, cfg) -> dict:
    out = {}
    for label in (BEFORE, *later_groups(cfg)):
        s, t, n = m[f"cross ab {label}"] - m[f"cross same {label}"], m[f"T {label}"], m[f"N {label}"]
        out |= {f"S {label}": s, f"T {label}": t, f"N {label}": n, f"carryover {label}": s / (t - n),
                f"G {label}": m[f"cross same {label}"] - n, f"H {label}": m[f"H {label}"]}
    out["G human"] = m["cross human"] - m["N human"]
    for label in later_groups(cfg):
        out |= {
            f"P {label}": out[f"S {label}"] / out[f"S {BEFORE}"],
            f"S {label} - before": out[f"S {label}"] - out[f"S {BEFORE}"],
            f"T {label} / before": out[f"T {label}"] / out[f"T {BEFORE}"],
            f"G {label} - human": out[f"G {label}"] - out["G human"],
            f"H {label} / before": out[f"H {label}"] / out[f"H {BEFORE}"],
        }
    for name, first, second in CONTRASTS:
        if f"P {first}" in out and f"P {second}" in out:
            out[name] = out[f"P {first}"] - out[f"P {second}"]
    return out


def derive(m, cfg) -> dict:
    out = {}
    for stage in STAGES:
        view = {k[len(stage) + 1:]: v for k, v in m.items() if k.startswith(stage + " ")}
        out |= {f"{stage} {k}": v for k, v in derived(view, cfg).items()}
    for label in (BEFORE, *later_groups(cfg)):
        out[f"R {label}"] = out[f"{REWRITTEN} S {label}"] / out[f"{WRITTEN} S {label}"]
    return out


def summarize(columns, cfg) -> dict:
    section = cfg[SECTION]
    point, draws = bootstrap_means({k: np.array(v) for k, v in columns.items()}, section["bootstrap"], section["bootstrap_seed"])
    estimate = derive(point, cfg)
    sampled = [derive(d, cfg) for d in draws]
    out = {}
    for key, value in estimate.items():
        low, high = percentile_interval([s[key] for s in sampled], section["ci_level"])
        out[key] = {"estimate": float(value), "ci_low": low, "ci_high": high}
    return out


def reading(out, stage, label, section) -> str:
    before, after, p = out[f"{stage} S {BEFORE}"], out[f"{stage} S {label}"], out[f"{stage} P {label}"]
    if before["ci_low"] <= 0:
        return "NO_EFFECT_BEFORE"
    if after["ci_low"] <= 0:
        return "ERASED"
    if p["ci_low"] >= section["survive_at"]:
        return "SURVIVES"
    if p["ci_high"] <= section["erased_at"]:
        return "MOSTLY_ERASED"
    return "PARTLY_SURVIVES"


def analyze(run_dir, cfg) -> dict:
    groups = groups_of(run_dir, cfg)
    pairs, prompts = pairs_of(run_dir, cfg, groups)
    if not prompts:
        raise SystemExit("No prompt has enough usable rewrites for every student. Check the samples and rewrites.")
    keys = list(groups)
    texts, index = family_texts(pairs, prompts, keys, cfg[h2.SECTION]["min_words"])
    matrix = embed_for(run_dir, texts, index, cfg[SECTION]["embedder"], "second_stage",
                       note="Rows are the texts of second_stage_analysis, both stages, one word budget per prompt. Keys: prompt|stage|base|source|seed.")
    columns, hits = defaultdict(list), []
    for pid in prompts:
        for stage in STAGES:
            table = prompt_table(matrix, index, pid, [(stage, *k) for k in keys])

            def d(first, second, table=table, stage=stage):
                return table[((stage, *first), (stage, *second))]

            for name, value in columns_of(d, cfg).items():
                columns[f"{stage} {name}"].append(value)
        for key in keys:
            written, rewritten = (rows_dense(matrix, index[(pid, (stage, *key))]) for stage in STAGES)
            hits += source_hits(written, rewritten, [clean(pair[0]) for pair in pairs[key][pid]])

    summary = summarize(columns, cfg)
    section = cfg[SECTION]
    readings = {label: {stage: reading(summary, stage, label, section) for stage in STAGES} for label in later_groups(cfg)}
    return {
        "readings": readings,
        "embedder": section["embedder"],
        "rewriter": cfg[h2.SECTION]["rewriter"],
        "students": {"|".join(map(str, k)): name for k, (_, name) in groups.items()},
        "prompts_used": len(prompts),
        "answers_used": sum(len(pairs[k][p]) for k in keys for p in prompts),
        "source_match": mean(hits),
        **summary,
        "style": style(pairs, prompts, keys, "persistence"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    for name in ("main_grid", h2.SECTION, extra_students.SECTION, stretch_students.SECTION, second_stage.SECTION, SECTION):
        verify_lock(cfg, args.run_dir, name)
    result = analyze(args.run_dir, cfg)
    path = results_dir(args.run_dir, MAIN, "stretch") / "second_stage.json"
    write_json(path, result)
    for label, by_stage in result["readings"].items():
        print(f"{label}: {by_stage[WRITTEN]}, rewritten {by_stage[REWRITTEN]}")
    for key in [f"{WRITTEN} S {BEFORE}", *(f"{WRITTEN} {k} {g}" for g in later_groups(cfg) for k in ("S", "P")), *(f"{WRITTEN} {c[0]}" for c in CONTRASTS)]:
        if key in result:
            v = result[key]
            print(f"  {key:34s} {v['estimate']:+.4f} [{v['ci_low']:+.4f}, {v['ci_high']:+.4f}]")
    print(f"source match {result['source_match']:.3f}, {result['answers_used']} answers on {result['prompts_used']} prompts")
    print(path)


if __name__ == "__main__":
    main()
