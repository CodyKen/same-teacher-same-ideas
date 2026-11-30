"""Second set of annotators for the three hand checks, in the locked `external_annotation` section.

Three annotators who are not authors labeled the author sheets a second time: external annotator N
took sheet aN of each check, with the same page and instructions and without the key. Their exports
are in runs/human_eval/<check>/external/. Each check is scored on these sheets by the score code of
its own locked section, the labels of the two groups are compared item by item, and the human
evaluation is also pooled over all six annotators and its follow-up refit on the external labels.

  python3 -m sameteacher.eval.external_annotation  ->  runs/results/main/human_eval/external.json
"""
import argparse

import numpy as np

from sameteacher.analysis import main_shared_teacher as h1
from sameteacher.core.config import add_common_args, load_yaml, read_json, write_json
from sameteacher.core.lock import verify_lock
from sameteacher.core.paths import MAIN, results_dir
from sameteacher.data import h3_data
from sameteacher.eval import h3_check, human_eval, human_eval_followup, rewrite_check
from sameteacher.eval.rewrite_check import fleiss_kappa, majority, wilson
from sameteacher.eval.stats import percentile_interval
from sameteacher.style_norm import main_retention

SECTION = "external_annotation"
MODULES = {"rewrite_fidelity": rewrite_check, "h3_rewrites": h3_check, "main_pairs": human_eval}


def read_labels(module, folder, annotators: int) -> dict:
    """{item_id: {annotator: {label: "Y" or "N"}}} from the filled sheets in `folder`."""
    if module is human_eval:
        labels, _ = module.read_sheets(folder, annotators)
        return {i: {a: {"same_idea": v} for a, v in by.items()} for i, by in labels.items()}
    return {i: dict(by) for i, by in module.read_sheets(folder, annotators).items()}


def with_pass(values: dict) -> dict:
    """The labels of one item, plus pass (kept Y and added N) in a rewrite check."""
    if "kept" not in values:
        return dict(values)
    return dict(values, **{"pass": "Y" if values["kept"] == "Y" and values["added"] == "N" else "N"})


def group_label(by_annotator: dict, names) -> dict:
    """An item's label in one group: the majority of each label, then pass from those majorities."""
    return with_pass({k: majority([v[k] for v in by_annotator.values()]) for k in names})


def cohen_kappa(a: list, b: list) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    observed = sum(x == y for x, y in zip(a, b)) / n
    expected = sum((a.count(c) / n) * (b.count(c) / n) for c in set(a) | set(b))
    return (observed - expected) / (1 - expected) if expected < 1 else float("nan")


def agreement(authors: dict, external: dict, key: dict, names) -> dict:
    ids = sorted(authors)
    if sorted(external) != ids:
        raise SystemExit("The external sheets do not hold the same items as the author sheets.")
    a, e = {i: group_label(authors[i], names) for i in ids}, {i: group_label(external[i], names) for i in ids}
    compared = list(a[ids[0]])
    out = {}
    for name in compared:
        x, y = [a[i][name] for i in ids], [e[i][name] for i in ids]
        out[name] = {"agree": float(np.mean([u == v for u, v in zip(x, y)])), "cohen_kappa": cohen_kappa(x, y),
                     "items": len(ids), "Y authors": x.count("Y"), "Y external": y.count("Y")}
    if "pass" in compared:
        real = [i for i in ids if key[i]["kind"] == "real"]
        out["real passed by authors only"] = sorted(i for i in real if a[i]["pass"] == "Y" and e[i]["pass"] == "N")
        out["real passed by external only"] = sorted(i for i in real if a[i]["pass"] == "N" and e[i]["pass"] == "Y")
    sheets = sorted({n for by in authors.values() for n in by})
    out["per sheet"] = {}
    for n in sheets:
        on_sheet = [i for i in ids if n in authors[i] and n in external[i]]
        x = {i: with_pass(authors[i][n]) for i in on_sheet}
        y = {i: with_pass(external[i][n]) for i in on_sheet}
        out["per sheet"][f"a{n}"] = {name: cohen_kappa([x[i][name] for i in on_sheet], [y[i][name] for i in on_sheet]) for name in compared}
        out["per sheet"][f"a{n}"]["items"] = len(on_sheet)
    six = [i for i in ids if len(authors[i]) == len(sheets) and len(external[i]) == len(sheets)]
    out["fleiss_kappa, all six"] = {name: fleiss_kappa([[with_pass(group[i][n])[name] for group in (authors, external) for n in sorted(group[i])] for i in six]) for name in compared}
    out["fleiss_kappa, all six"]["items"] = len(six)
    return out


def pooled_pass(authors: dict, external: dict, key: dict, names, level: float) -> dict:
    """Pass rate of real items when an item passes only if both groups pass it."""
    real = [i for i in sorted(authors) if key[i]["kind"] == "real"]
    both = sum(group_label(authors[i], names)["pass"] == "Y" and group_label(external[i], names)["pass"] == "Y" for i in real)
    return {"real, passed by both groups": wilson(both, len(real), level)}


def pooled_pairs(authors: dict, external: dict, key: dict, section: dict) -> dict:
    """Each pair's share of Y over all six annotators, by kind, with the main_human_eval bootstrap."""
    share = {i: np.mean([v["same_idea"] == "Y" for group in (authors, external) for v in group[i].values()]) for i in authors}
    hits = {k: np.array([share[i] for i in sorted(share) if key[i]["kind"] == k]) for k in ("same", "different")}
    rng = np.random.default_rng(section["bootstrap_seed"])
    draws = [rng.choice(hits["same"], hits["same"].size).mean() - rng.choice(hits["different"], hits["different"].size).mean() for _ in range(section["bootstrap"])]
    low, high = percentile_interval(draws, section["ci_level"])
    return {"mean share of Y, same": float(hits["same"].mean()), "mean share of Y, different": float(hits["different"].mean()),
            "same minus different": {"estimate": float(hits["same"].mean() - hits["different"].mean()), "ci_low": low, "ci_high": high},
            "pairs": {k: int(v.size) for k, v in hits.items()}}


def check_result(run_dir, cfg, check: str) -> dict:
    section, module = cfg[SECTION], MODULES[check]
    folder = module.check_dir(run_dir)
    sheets = folder / section["folder"]
    annotators = cfg[module.SECTION]["annotators"]
    key = read_json(folder / "key_DO_NOT_OPEN.json")
    authors, external = read_labels(module, folder, annotators), read_labels(module, sheets, annotators)
    names = module.LABELS
    out = {"scores": module.score(run_dir, cfg, sheets=sheets), "agreement": agreement(authors, external, key, names)}
    if check == "main_pairs":
        out["pooled"] = pooled_pairs(authors, external, key, cfg[human_eval.SECTION])
        if section["followup_refit"]:
            out["followup"] = human_eval_followup.analyze(run_dir, cfg, sheets=sheets)
    else:
        out["pooled"] = pooled_pass(authors, external, key, names, section["ci_level"])
    return out


def analyze(run_dir, cfg) -> dict:
    return {check: check_result(run_dir, cfg, check) for check in cfg[SECTION]["checks"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    for name in ("main_grid", h1.SECTION, main_retention.SECTION, rewrite_check.SECTION, h3_data.SECTION, h3_data.TRAINING_SECTION,
                 h3_check.SECTION, human_eval.SECTION, human_eval_followup.SECTION, SECTION):
        verify_lock(cfg, args.run_dir, name)
    result = analyze(args.run_dir, cfg)
    path = results_dir(args.run_dir, MAIN, "human_eval") / "external.json"
    write_json(path, result)
    for check, out in result.items():
        print(check, {k: out["agreement"][k] for k in out["agreement"] if k in ("pass", "same_idea")})
    print(path)


if __name__ == "__main__":
    main()
