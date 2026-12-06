"""Students trained on one mixture of the three teachers, against single-teacher, human-data and untuned
students and the students after a later stage on human answers, in one analysis.

Groups are keyed (base, source, seed): single-teacher students (base, teacher, seed), mixed students
(base, "mixed", seed), the virtual mixture (base, "virtual", seed), human-data students (base, "human",
seed), untuned bases (base, "untuned", 0) and later-stage students (base, "teacher>stage", seed). The
virtual mixture is not a model: its answers on a prompt are the first min_pairs answers of each teacher's
student of that base and seed, so its distances are those of a student that reproduces the mixture of the
three students exactly. Answers, rewrites, word budgets, prompts and the bootstrap are handled as in
`second_stage`; the quantities and readings are defined in the locked `mixed_teacher_analysis` section.

  python3 -m sameteacher.analysis.mixed_teacher               ->  runs/results/main/mixed_teacher/mixed_teacher.json
  python3 -m sameteacher.analysis.mixed_teacher --prediction  ->  runs/results/main/mixed_teacher/prediction.json

The prediction leaves out the mixed students, which need not exist yet, and reads the virtual mixture in
their place, so it can be computed and recorded before any mixed student is trained.
"""
import argparse
import hashlib
import itertools
import json
from collections import defaultdict

import numpy as np

from sameteacher.analysis import second_stage
from sameteacher.analysis.extra_baselines import UNTUNED, family_groups, family_texts, mean
from sameteacher.analysis.teacher_match import cache_paths, key_name
from sameteacher.core.config import add_common_args, load_yaml, read_json, write_json
from sameteacher.core.grid import main_cells
from sameteacher.core.lock import verify_lock
from sameteacher.core.paths import MAIN, results_dir
from sameteacher.core.text import LIST_MARKER, MARKDOWN
from sameteacher.data import extra_students, mixed_teacher, stretch_students
from sameteacher.data import second_stage as second_stage_data
from sameteacher.eval.embed import embed_texts
from sameteacher.eval.stats import bootstrap_means, percentile_interval
from sameteacher.style_norm import main_retention as h2
from sameteacher.style_norm.pilot_retention import STAGES
from sameteacher.style_norm.rewrite_students import rewrites_path

SECTION = "mixed_teacher_analysis"
MIXED, VIRTUAL, HUMAN = mixed_teacher.SOURCE, "virtual", "human"
WRITTEN, REWRITTEN = STAGES


# ---------------------------------------------------------------- groups and texts

def groups_of(run_dir, cfg, with_mixed: bool = True) -> dict:
    """{(base, source, seed): (stage, student)} for every model compared (the virtual mixture is not one)."""
    spec = cfg[mixed_teacher.SECTION]
    bases, seeds, teachers = spec["bases"], spec["seeds"], spec["teachers"]
    groups = {(c["base"], c["teacher"], c["seed"]): (MAIN, c["student"]) for c in main_cells(cfg["main_grid"])
              if c["base"] in bases and c["seed"] in seeds and c["teacher"] in teachers}
    groups |= {(b, HUMAN, s): ("human", extra_students.human_name(b, s)) for b in bases for s in seeds}
    groups |= {k: v for k, v in family_groups(run_dir, cfg, "untuned").items() if k[1] == UNTUNED and k[0] in bases}
    groups |= {k: v for k, v in second_stage.groups_of(run_dir, cfg).items() if ">" in k[1]}
    if with_mixed:
        groups |= {(r["base"], MIXED, r["seed"]): (r["stage"], r["student"]) for r in read_json(mixed_teacher.manifest_path(run_dir))["runs"]}
    return groups


def pairs_of(run_dir, cfg, groups) -> tuple[dict, list[str]]:
    norm = cfg[h2.SECTION]
    students = [(stage, name, key) for key, (stage, name) in groups.items()]
    sources = h2.select_student_sources(run_dir, students, norm["samples_per_cell"])
    files = [h2.rewrites_path(run_dir), *(rewrites_path(run_dir, w) for w in ("extra", "stretch", "second_stage", "mixed_teacher"))]
    return h2.matched_pairs(run_dir, list(groups), sources, norm["min_pairs"], [f for f in files if f.exists()])


def embed_reusing(run_dir, texts, index, embedder: str, name: str, reuse: list[str]) -> np.ndarray:
    """Embeddings of the texts, cached under `name` with the texts themselves, taking every text already
    embedded under one of the `reuse` names from that cache (the final analysis shares most texts with the
    prediction)."""
    matrix_path, index_path = cache_paths(run_dir, embedder, name)
    texts_path = matrix_path.with_suffix(".texts.json")
    digest = hashlib.sha256("\n".join(texts).encode()).hexdigest()
    if matrix_path.exists() and index_path.exists() and json.loads(index_path.read_text())["texts_sha256"] == digest:
        return np.load(matrix_path)
    known = {}
    for other in reuse:
        other_matrix, _ = cache_paths(run_dir, embedder, other)
        if other_matrix.exists() and other_matrix.with_suffix(".texts.json").exists():
            vectors = np.load(other_matrix)
            known |= {t: vectors[i] for i, t in enumerate(json.loads(other_matrix.with_suffix(".texts.json").read_text()))}
    missing = sorted({t for t in texts if t not in known})
    print(f"embedding {len(missing)} of {len(set(texts))} distinct texts; {len(set(texts)) - len(missing)} reused", flush=True)
    if missing:
        known |= dict(zip(missing, np.asarray(embed_texts(missing, embedder), dtype=np.float32)))
    matrix = np.stack([known[t] for t in texts]).astype(np.float32)
    matrix_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(matrix_path, matrix)
    texts_path.write_text(json.dumps(texts))
    index_path.write_text(json.dumps({
        "embedder": embedder, "texts_sha256": digest,
        "note": "Rows are the texts of mixed_teacher_analysis, both stages, one word budget per prompt. Keys: prompt|stage|base|source|seed.",
        "index": {key_name(pid, key): rows for (pid, key), rows in index.items()},
    }))
    return matrix


def add_virtual(index, prompts, cfg) -> list[tuple]:
    """Index the virtual mixture of every base and seed on the rows of its single-teacher students."""
    spec, per_teacher = cfg[mixed_teacher.SECTION], cfg[h2.SECTION]["min_pairs"]
    keys = [(b, VIRTUAL, s) for b in spec["bases"] for s in spec["seeds"]]
    for pid in prompts:
        for stage in STAGES:
            for b, _, s in keys:
                index[(pid, (stage, b, VIRTUAL, s))] = [i for t in spec["teachers"] for i in index[(pid, (stage, b, t, s))][:per_teacher]]
    return keys


def distance_table(matrix, index, pid, keys) -> tuple[dict, dict]:
    """Energy distance between every pair of groups on one prompt, and each group's spread (the
    mean Euclidean distance between two of its own answers)."""
    rows = [i for k in keys for i in index[(pid, k)]]
    block = np.asarray(matrix[rows], dtype=np.float64)
    pairwise = np.sqrt(np.clip(2.0 - 2.0 * (block @ block.T), 0.0, None))
    spans, start = {}, 0
    for k in keys:
        spans[k] = slice(start, start + len(index[(pid, k)]))
        start += len(index[(pid, k)])
    within = {k: float(pairwise[s, s].sum()) / ((s.stop - s.start) * (s.stop - s.start - 1)) for k, s in spans.items()}
    table = {}
    for first, second in itertools.combinations(keys, 2):
        table[(first, second)] = table[(second, first)] = 2 * float(pairwise[spans[first], spans[second]].mean()) - within[first] - within[second]
    return table, within


# ---------------------------------------------------------------- per-prompt columns

def model_sources(cfg, with_mixed: bool) -> list[str]:
    """Sources with two seeds on both bases: each teacher, the mixture(s) and each later stage of each of its teachers."""
    later = [f"{t}>{g}" for g in second_stage.later_groups(cfg) for t in cfg[stretch_students.SECTION]["persistence"]["teachers"]]
    return [*cfg[mixed_teacher.SECTION]["teachers"], *([MIXED] if with_mixed else []), VIRTUAL, *later]


def columns_of(d, within, cfg, with_mixed: bool) -> dict:
    spec = cfg[mixed_teacher.SECTION]
    (x, y), seeds, teachers = spec["bases"], spec["seeds"], spec["teachers"]
    out = {}
    for f in [*model_sources(cfg, with_mixed), HUMAN]:
        out[f"N {f}"] = mean(d((z, f, i), (z, f, j)) for z in (x, y) for i, j in itertools.combinations(seeds, 2))
        out[f"cross {f}"] = mean(d((x, f, i), (y, f, j)) for i in seeds for j in seeds)
        out[f"spread {f}"] = mean(within[(z, f, i)] for z in (x, y) for i in seeds)
        if f != HUMAN:
            out[f"H raw {f}"] = mean(d((z, f, i), (z, HUMAN, j)) for z in (x, y) for i in seeds for j in seeds)
    for f in ([MIXED] if with_mixed else []) + [VIRTUAL]:
        for t in teachers:
            out[f"M raw {f} {t}"] = mean(d((z, f, i), (z, t, j)) for z in (x, y) for i in seeds for j in seeds)
    out["U"] = d((x, UNTUNED, 0), (y, UNTUNED, 0))
    out[f"spread {UNTUNED}"] = mean(within[(z, UNTUNED, 0)] for z in (x, y))
    return out


# ---------------------------------------------------------------- derived quantities

def derived(m, cfg, with_mixed: bool) -> dict:
    spec = cfg[mixed_teacher.SECTION]
    teachers = spec["teachers"]
    out = {"N human": m["N human"], "G human": m["cross human"] - m["N human"], "spread human": m["spread human"],
           "U": m["U"], f"spread {UNTUNED}": m[f"spread {UNTUNED}"]}
    for f in model_sources(cfg, with_mixed):
        out |= {f"N {f}": m[f"N {f}"], f"G {f}": m[f"cross {f}"] - m[f"N {f}"], f"spread {f}": m[f"spread {f}"],
                f"H {f}": m[f"H raw {f}"] - (m[f"N {f}"] + m["N human"]) / 2}
    # Group means: single over its teachers, each later stage over its teachers.
    stages = {"single": teachers}
    stages |= {g: [f"{t}>{g}" for t in cfg[stretch_students.SECTION]["persistence"]["teachers"]] for g in second_stage.later_groups(cfg)}
    for label, members in stages.items():
        for q in ("N", "G", "H", "spread"):
            out[f"{q} {label}"] = float(np.mean([out[f"{q} {f}"] for f in members]))
    mixtures = ([MIXED] if with_mixed else []) + [VIRTUAL]
    for f in mixtures:
        out[f"c_H {f}"] = 1 - out[f"H {f}"] / out["H single"]
        out[f"c_spread {f}"] = (out[f"spread {f}"] - out["spread single"]) / (out["spread human"] - out["spread single"])
        out[f"G {f} - single"] = out[f"G {f}"] - out["G single"]
        for t in teachers:
            out[f"M {f} {t}"] = m[f"M raw {f} {t}"] - (out[f"N {f}"] + out[f"N {t}"]) / 2
    if with_mixed:
        for q in ("H", "spread", "G"):
            out[f"{q} mixed - virtual"] = out[f"{q} {MIXED}"] - out[f"{q} {VIRTUAL}"]
    for label in ["single", *mixtures, HUMAN, *second_stage.later_groups(cfg)]:
        out[f"U - G {label}"] = out["U"] - out[f"G {label}"]
    for label in ["single", *mixtures, UNTUNED, *second_stage.later_groups(cfg)]:
        out[f"spread {label} - human"] = out[f"spread {label}"] - out["spread human"]
    return out


def derive(m, cfg, with_mixed: bool) -> dict:
    out = {}
    for stage in STAGES:
        view = {k[len(stage) + 1:]: v for k, v in m.items() if k.startswith(stage + " ")}
        out |= {f"{stage} {k}": v for k, v in derived(view, cfg, with_mixed).items()}
    return out


def summarize(columns, cfg, with_mixed: bool) -> dict:
    section = cfg[SECTION]
    point, draws = bootstrap_means({k: np.array(v) for k, v in columns.items()}, section["bootstrap"], section["bootstrap_seed"])
    estimate = derive(point, cfg, with_mixed)
    sampled = [derive(d, cfg, with_mixed) for d in draws]
    out = {}
    for key, value in estimate.items():
        low, high = percentile_interval([s[key] for s in sampled], section["ci_level"])
        out[key] = {"estimate": float(value), "ci_low": low, "ci_high": high}
    return out


def toward(value: dict, at: float) -> str:
    if value["ci_low"] >= at:
        return "MOVES_TOWARD_HUMANS"
    if value["ci_high"] < at:
        return "STAYS_WITH_TEACHERS"
    return "PARTWAY"


def bases_reading(value: dict) -> str:
    if value["ci_high"] < 0:
        return "CLOSER"
    if value["ci_low"] > 0:
        return "FARTHER"
    return "NOT_DIFFERENT"


def readings(out, source: str, section) -> dict:
    return {stage: {"toward humans": toward(out[f"{stage} c_H {source}"], section["toward_at"]),
                    "spread": toward(out[f"{stage} c_spread {source}"], section["toward_at"]),
                    "bases": bases_reading(out[f"{stage} G {source} - single"])} for stage in STAGES}


def style(pairs, prompts, keys) -> dict:
    """Mean words and formatted share of every source, written and rewritten, over the answers used."""
    texts = defaultdict(lambda: ([], []))
    for key in keys:
        for pid in prompts:
            for pair in pairs[key][pid]:
                for s in range(len(STAGES)):
                    texts[key[1]][s].append(pair[s])
    return {f"{source} {stage}": {"mean_words": mean(len(t.split()) for t in stages[s]),
                                  "formatted_share": mean(bool(MARKDOWN.search(t) or LIST_MARKER.search(t) or "\n" in t.strip()) for t in stages[s])}
            for source, stages in sorted(texts.items()) for s, stage in enumerate(STAGES)}


# ---------------------------------------------------------------- analysis

def analyze(run_dir, cfg, with_mixed: bool = True) -> dict:
    groups = groups_of(run_dir, cfg, with_mixed)
    pairs, prompts = pairs_of(run_dir, cfg, groups)
    if not prompts:
        raise SystemExit("No prompt has enough usable rewrites for every student. Check the samples and rewrites.")
    keys = list(groups)
    texts, index = family_texts(pairs, prompts, keys, cfg[h2.SECTION]["min_words"])
    name = "mixed_teacher" if with_mixed else "mixed_teacher_prediction"
    matrix = embed_reusing(run_dir, texts, index, cfg[SECTION]["embedder"], name, reuse=["mixed_teacher_prediction"])
    all_keys = keys + add_virtual(index, prompts, cfg)
    columns = defaultdict(list)
    for pid in prompts:
        for stage in STAGES:
            table, within = distance_table(matrix, index, pid, [(stage, *k) for k in all_keys])

            def d(first, second, table=table, stage=stage):
                return table[((stage, *first), (stage, *second))]

            spreads = {k: within[(stage, *k)] for k in all_keys}
            for column, value in columns_of(d, spreads, cfg, with_mixed).items():
                columns[f"{stage} {column}"].append(value)

    summary = summarize(columns, cfg, with_mixed)
    section = cfg[SECTION]
    return {
        "readings": readings(summary, MIXED if with_mixed else VIRTUAL, section),
        "readings_of": MIXED if with_mixed else f"{VIRTUAL} (prediction; no mixed students)",
        "embedder": section["embedder"],
        "rewriter": cfg[h2.SECTION]["rewriter"],
        "students": {"|".join(map(str, k)): student for k, (_, student) in groups.items()},
        "prompts_used": len(prompts),
        "answers_used": sum(len(pairs[k][p]) for k in keys for p in prompts),
        **summary,
        "style": style(pairs, prompts, keys),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    parser.add_argument("--prediction", action="store_true", help="Leave out the mixed students and read the virtual mixture")
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    for name in ("main_grid", h2.SECTION, extra_students.SECTION, stretch_students.SECTION, second_stage_data.SECTION,
                 second_stage.SECTION, mixed_teacher.SECTION, SECTION):
        verify_lock(cfg, args.run_dir, name)
    with_mixed = not args.prediction
    result = analyze(args.run_dir, cfg, with_mixed)
    path = results_dir(args.run_dir, MAIN, "mixed_teacher") / ("mixed_teacher.json" if with_mixed else "prediction.json")
    write_json(path, result)
    print(f"readings of {result['readings_of']}: {result['readings']}")
    shown = ["H single", "H virtual", "H mixed", "c_H virtual", "c_H mixed", "spread single", "spread virtual", "spread mixed",
             "spread human", "c_spread virtual", "c_spread mixed", "G single", "G virtual", "G mixed", "G virtual - single",
             "G mixed - single", "G human", "U", "U - G single", "U - G human", "U - G new150", "spread new150 - human"]
    for stage in STAGES:
        for key in shown:
            v = result.get(f"{stage} {key}")
            if v:
                print(f"  {stage} {key:24s} {v['estimate']:+.4f} [{v['ci_low']:+.4f}, {v['ci_high']:+.4f}]")
    print(f"{result['answers_used']} answers on {result['prompts_used']} prompts -> {path}")


if __name__ == "__main__":
    main()
