"""How often two training draws of one teacher give the same answer (descriptive, no decision rule, so no lock).

Every main-grid student trains on its own draw of its teacher's answers to the same training prompts
(main_grid.draws). The draws are sampled independently, so two of them can give one prompt the same
answer. For every pair of draws of one teacher this counts the prompts that both draws answer and the
share on which the two answers are equal after lowercasing and collapsing whitespace. For reference, the
same share between the draws of two teachers with the same draw index.

Usage: python3 -m sameteacher.analysis.draw_overlap
Result: runs/results/main/training_data/draw_overlap.json
"""
import argparse
import itertools

from sameteacher.core.config import add_common_args, load_yaml, read_jsonl, write_json
from sameteacher.core.grid import all_reps
from sameteacher.core.lock import verify_lock
from sameteacher.core.paths import MAIN, results_dir, train_file


def normalize(text: str) -> str:
    return " ".join(text.split()).lower()


def same_and_shared(a: dict, b: dict) -> tuple[int, int]:
    shared = a.keys() & b.keys()
    return sum(a[p] == b[p] for p in shared), len(shared)


def share(pairs: list[tuple[int, int]]) -> float:
    return sum(s for s, _ in pairs) / sum(n for _, n in pairs)


def overlap(draws: dict) -> dict:
    """draws: {teacher: [{prompt: normalized answer} for each draw, in draw order]}."""
    within = {}
    for teacher, ds in draws.items():
        pairs = [same_and_shared(a, b) for a, b in itertools.combinations(ds, 2)]
        within[teacher] = {"draws": len(ds), "pairs of draws": len(pairs), "same answer": share(pairs),
                           "lowest pair": min(s / n for s, n in pairs), "highest pair": max(s / n for s, n in pairs)}
    between = {f"{a}-{b}": share([same_and_shared(x, y) for x, y in zip(draws[a], draws[b])])
               for a, b in itertools.combinations(sorted(draws), 2)}
    return {"within teacher": within, "between teachers, same draw": between}


def main() -> None:
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    verify_lock(cfg, args.run_dir, "main_grid")
    main_cfg = cfg["main_grid"]
    draws = {t: [{r["prompt"]: normalize(r["response"]) for r in read_jsonl(train_file(args.run_dir, t, rep))}
                 for rep in all_reps(main_cfg)] for t in main_cfg["teachers"]}
    out = {"note": "share of prompts on which two training draws give the same answer (case and whitespace ignored); "
                   "descriptive, no state", **overlap(draws)}
    path = results_dir(args.run_dir, MAIN, "training_data") / "draw_overlap.json"
    write_json(path, out)
    for teacher, row in out["within teacher"].items():
        print(f"{teacher}: {row['same answer']:.4f} ({row['lowest pair']:.4f} to {row['highest pair']:.4f})")
    print(out["between teachers, same draw"])
    print(f"-> {path}")


if __name__ == "__main__":
    main()
