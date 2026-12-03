"""Whether a second stage brings the bases closer because they share one human file.

Every student of a second-stage arm trains on one human file, so the distance G between one teacher's
students on two bases after the stage cannot tell sharing that file from training on human answers in
general. The arms same150 and new150 train for the same 150 steps on disjoint files (Dolly's human answers
to the training prompts and to new prompts). Crossing the bases with the two files, with the teacher held
fixed, gives the shared-teacher design with the final file in place of the teacher:

  S_file      cross-base distance between students of different files minus that between students of
              one file; the base distance and the seed noise cancel
  G_shared    cross-base distance within a file, minus seed noise (the G of the two arms)
  G_disjoint  cross-base distance across the files, minus seed noise (= G_shared + S_file)

Students, answers, rewrites, prompts, word budgets and embeddings are those of `second_stage`; quantities,
readings and the prediction are in the locked `second_stage_files` section.

  python3 -m sameteacher.analysis.second_stage_files  ->  runs/results/main/stretch/second_stage_files.json
"""
import argparse
import itertools
from collections import defaultdict

import numpy as np

from sameteacher.analysis import second_stage as ss
from sameteacher.analysis.extra_baselines import family_texts, mean
from sameteacher.analysis.main_shared_teacher import prompt_table
from sameteacher.analysis.teacher_match import embed_for
from sameteacher.core.config import add_common_args, load_yaml, write_json
from sameteacher.core.lock import verify_lock
from sameteacher.core.paths import MAIN, results_dir
from sameteacher.data import extra_students, second_stage, stretch_students
from sameteacher.eval.stats import bootstrap_means, percentile_interval
from sameteacher.style_norm import main_retention as h2

SECTION = "second_stage_files"


def columns_of(d, cfg) -> dict:
    """Per-prompt distances behind S_file, T_file, N_file and G before the later stage."""
    spec = cfg[stretch_students.SECTION]["persistence"]
    (x, y), teachers, seeds = spec["bases"], spec["teachers"], spec["seeds"]
    fa, fb = (ss.tag(arm) for arm in cfg[SECTION]["arms"])

    def cross_base(s, p, q):
        """X on file p and Y on file q, averaged with the swap, over all seed pairs."""
        return mean((d((x, s + p, i), (y, s + q, j)) + d((x, s + q, i), (y, s + p, j))) / 2 for i in seeds for j in seeds)

    return {
        "within": mean((cross_base(s, fa, fa) + cross_base(s, fb, fb)) / 2 for s in teachers),
        "cross": mean(cross_base(s, fa, fb) for s in teachers),
        "T file": mean(d((z, s + fa, i), (z, s + fb, j)) for z in (x, y) for s in teachers for i in seeds for j in seeds),
        "N file": mean(d((z, s + f, i), (z, s + f, j)) for z in (x, y) for s in teachers for f in (fa, fb)
                       for i, j in itertools.combinations(seeds, 2)),
        "within before": mean(d((x, s, i), (y, s, j)) for s in teachers for i in seeds for j in seeds),
        "N before": mean(d((z, s, i), (z, s, j)) for z in (x, y) for s in teachers for i, j in itertools.combinations(seeds, 2)),
    }


def ratio(a: float, b: float) -> float:
    return a / b if b else float("nan")


def derived(m: dict) -> dict:
    s_file, n = m["cross"] - m["within"], m["N file"]
    g_shared, g_disjoint, g_before = m["within"] - n, m["cross"] - n, m["within before"] - m["N before"]
    return {"S_file": s_file, "T_file": m["T file"], "N_file": n, "carryover_file": ratio(s_file, m["T file"] - n),
            "G_shared": g_shared, "G_disjoint": g_disjoint, "G_before": g_before,
            "G_disjoint - G_before": g_disjoint - g_before,
            "S_file / (G_before - G_shared)": ratio(s_file, g_before - g_shared)}


def derive(m: dict) -> dict:
    out = {}
    for stage in ss.STAGES:
        view = {k[len(stage) + 1:]: v for k, v in m.items() if k.startswith(stage + " ")}
        out |= {f"{stage} {k}": v for k, v in derived(view).items()}
    return out


def summarize(columns: dict, section: dict) -> dict:
    point, draws = bootstrap_means({k: np.asarray(v) for k, v in columns.items()}, section["bootstrap"], section["bootstrap_seed"])
    estimate, sampled = derive(point), [derive(d) for d in draws]
    return {k: dict(zip(("estimate", "ci_low", "ci_high"), (float(v), *percentile_interval([s[k] for s in sampled], section["ci_level"]))))
            for k, v in estimate.items()}


def readings(summary: dict, stage: str) -> dict:
    closer = summary[f"{stage} G_disjoint - G_before"]["ci_high"] < 0
    effect = summary[f"{stage} S_file"]["ci_low"] > 0
    return {"closer": "CLOSER_WITHOUT_SHARED_FILE" if closer else "NOT_CLOSER_WITHOUT_SHARED_FILE",
            "file": "FILE_EFFECT" if effect else "NO_FILE_EFFECT_DETECTED"}


def analyze(run_dir, cfg) -> dict:
    groups = ss.groups_of(run_dir, cfg)
    pairs, prompts = ss.pairs_of(run_dir, cfg, groups)
    if not prompts:
        raise SystemExit("No prompt has enough usable rewrites for every student. Check the samples and rewrites.")
    keys = list(groups)
    texts, index = family_texts(pairs, prompts, keys, cfg[h2.SECTION]["min_words"])
    matrix = embed_for(run_dir, texts, index, cfg[SECTION]["embedder"], "second_stage",
                       note="Rows are the texts of second_stage_analysis, both stages, one word budget per prompt. Keys: prompt|stage|base|source|seed.")
    columns = defaultdict(list)
    for pid in prompts:
        for stage in ss.STAGES:
            table = prompt_table(matrix, index, pid, [(stage, *k) for k in keys])

            def d(first, second, table=table, stage=stage):
                return table[((stage, *first), (stage, *second))]

            for name, value in columns_of(d, cfg).items():
                columns[f"{stage} {name}"].append(value)
    summary = summarize(columns, cfg[SECTION])
    return {"readings": {stage: readings(summary, stage) for stage in ss.STAGES},
            "arms": cfg[SECTION]["arms"], "embedder": cfg[SECTION]["embedder"], "prompts_used": len(prompts),
            **summary}


def main() -> None:
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    for name in ("main_grid", h2.SECTION, extra_students.SECTION, stretch_students.SECTION, second_stage.SECTION,
                 ss.SECTION, SECTION):
        verify_lock(cfg, args.run_dir, name)
    result = analyze(args.run_dir, cfg)
    path = results_dir(args.run_dir, MAIN, "stretch") / "second_stage_files.json"
    write_json(path, result)
    print(result["readings"])
    for key, v in result.items():
        if isinstance(v, dict) and "ci_low" in v:
            print(f"{key:42s} {v['estimate']:+.4f} [{v['ci_low']:+.4f}, {v['ci_high']:+.4f}]")
    print(f"{result['prompts_used']} prompts -> {path}")


if __name__ == "__main__":
    main()
