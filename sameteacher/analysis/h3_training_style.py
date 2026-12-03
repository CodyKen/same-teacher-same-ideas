"""Length and formatting of the H3 training answers (descriptive and exploratory, no decision rule, so no lock).

Asks whether a cross-style rewrite takes on its rewriting teacher's surface style. On the prompts of
the H3 training files, it gives the mean word count and the formatted share (h3_analysis.formatted) of
each direction's training answers (content teacher's answers rewritten by the style teacher, pooled over
the four files of a direction) and of each teacher's own answers in the draws that H3 rewrites. A
direction's position is the share of the gap between the content teacher's and the style teacher's own
answers that its rewrites cross, with the formula h3_analysis uses for the students, so a mean beyond the
content teacher's sits at 0 (self rewrites: toward the other teacher). Intervals bootstrap prompts with the
settings of the locked h3_analysis section.

Usage: python3 -m sameteacher.analysis.h3_training_style
Result: runs/results/main/h3/training_style.json
"""
import argparse
from collections import defaultdict

import numpy as np

from sameteacher.analysis.h3_analysis import SECTION as ANALYSIS, formatted
from sameteacher.core.config import add_common_args, load_yaml, read_jsonl, write_json
from sameteacher.core.lock import verify_lock
from sameteacher.core.paths import MAIN, results_dir, train_file
from sameteacher.data import h3_data
from sameteacher.eval.stats import bootstrap_means, percentile_interval

MEASURES = {"length": lambda t: len(t.split()), "formatting": formatted}


def texts_by_group(run_dir, cfg) -> tuple[dict, list[str]]:
    """{group: {prompt: [answers]}} for groups 'own <teacher>' and '<content> in <style>', on the kept prompts."""
    files = h3_data.files(cfg)
    groups = defaultdict(lambda: defaultdict(list))
    for f in files:
        for row in read_jsonl(h3_data.h3_dir(run_dir) / f"{f['student']}.jsonl"):
            groups[f"{f['content']} in {f['style']}"][row["prompt"]].append(row["response"])
    prompts = sorted(set.intersection(*[set(g) for g in groups.values()]))
    keep = set(prompts)
    for teacher, rep in sorted({(f["content"], f["rep"]) for f in files}):
        for row in read_jsonl(train_file(run_dir, teacher, rep)):
            if row["prompt"] in keep:
                groups[f"own {teacher}"][row["prompt"]].append(row["response"])
    return groups, prompts


def columns(groups: dict, prompts: list[str]) -> dict:
    """Per-prompt means of each measure for each group."""
    return {f"{m} | {g}": np.array([np.mean([fn(t) for t in by_prompt[p]]) for p in prompts])
            for g, by_prompt in groups.items() for m, fn in MEASURES.items()}


def position(x: float, source: float, target: float) -> float:
    """Figure 3's position (1 - i)/2 with i = (|x - target| - |x - source|)/|target - source|
    (h3_analysis.student_index): the share of the gap crossed, 0 beyond the source and 1 beyond the target."""
    return (1 - (abs(x - target) - abs(x - source)) / abs(target - source)) / 2


def positions(means: dict, teachers: list[str]) -> dict:
    out = {}
    for content in teachers:
        for style in teachers:
            target = style if style != content else next(t for t in teachers if t != content)
            out[f"{content} in {style}"] = {
                m: position(means[f"{m} | {content} in {style}"], means[f"{m} | own {content}"],
                            means[f"{m} | own {target}"]) for m in MEASURES}
    cross = [k for k in out if k.split(" in ")[0] != k.split(" in ")[1]]
    out["cross pooled"] = {m: float(np.mean([out[k][m] for k in cross])) for m in MEASURES}
    return out


def summarize(cols: dict, teachers: list[str], n_boot: int, seed: int, level: float) -> dict:
    point, draws = bootstrap_means(cols, n_boot, seed)
    est, boot = positions(point, teachers), [positions(d, teachers) for d in draws]
    pos = {k: {m: dict(zip(("estimate", "ci_low", "ci_high"),
                           (float(est[k][m]), *percentile_interval([b[k][m] for b in boot], level))))
               for m in MEASURES} for k in est}
    groups = sorted({name.split(" | ")[1] for name in cols})
    style = {g: {"mean_words": float(point[f"length | {g}"]), "formatted_share": float(point[f"formatting | {g}"])}
             for g in groups}
    return {"style": style, "position": pos}


def main() -> None:
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    for name in ("main_grid", h3_data.SECTION, h3_data.TRAINING_SECTION, ANALYSIS):
        verify_lock(cfg, args.run_dir, name)
    groups, prompts = texts_by_group(args.run_dir, cfg)
    section = cfg[ANALYSIS]
    out = {"note": "length and formatting of the H3 training answers; position 0 = content teacher's own answers, "
                   "1 = style teacher's (self rewrites: the other teacher's); exploratory, no state",
           "prompts": len(prompts),
           **summarize(columns(groups, prompts), list(cfg[h3_data.SECTION]["teachers"]),
                       section["bootstrap"], section["bootstrap_seed"], section["ci_level"])}
    path = results_dir(args.run_dir, MAIN, "h3") / "training_style.json"
    write_json(path, out)
    for g, row in out["style"].items():
        print(f"{g:22s} words {row['mean_words']:.4f}  formatted {row['formatted_share']:.4f}")
    for k, row in out["position"].items():
        print(f"{k:22s} " + "  ".join(f"{m} {v['estimate']:.4f} [{v['ci_low']:.4f}, {v['ci_high']:.4f}]" for m, v in row.items()))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
