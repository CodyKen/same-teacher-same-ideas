"""One example of the H3 cross-style training data, chosen by a fixed rule (exploratory, no lock).

Rule: the first prompt, in file order, of the cross-style training files of the Qwen (X) seed-0
students. For that prompt the result holds the draw of each teacher that those students' sources
come from and the other teacher's rewrite of it, with word counts.

Usage: python3 -m sameteacher.analysis.h3_example
Result: runs/results/main/h3/example.json
"""
import argparse

from sameteacher.core.config import add_common_args, load_yaml, read_jsonl, write_json
from sameteacher.core.paths import MAIN, results_dir, train_file
from sameteacher.data import h3_data

BASE, SEED = "X", 0


def cross_files(cfg) -> list[dict]:
    return [f for f in h3_data.files(cfg) if f["base"] == BASE and f["seed"] == SEED and f["condition"] == "cross"]


def example(run_dir, cfg) -> dict:
    files = cross_files(cfg)
    rewrites = {f["content"]: {r["prompt"]: r["response"] for r in read_jsonl(h3_data.h3_dir(run_dir) / f"{f['student']}.jsonl")}
                for f in files}
    order = [r["prompt"] for r in read_jsonl(h3_data.h3_dir(run_dir) / f"{files[0]['student']}.jsonl")]
    prompt = next(p for p in order if all(p in r for r in rewrites.values()))
    pairs = []
    for f in files:
        source = {r["prompt"]: r["response"] for r in read_jsonl(train_file(run_dir, f["content"], f["rep"]))}[prompt]
        rewrite = rewrites[f["content"]][prompt]
        pairs.append({"content_teacher": f["content"], "rewriting_teacher": f["style"], "draw": f["rep"],
                      "student": f["student"], "source": source, "rewrite": rewrite,
                      "source_words": len(source.split()), "rewrite_words": len(rewrite.split())})
    return {"note": "H3 cross-style training example, first prompt of the Qwen seed-0 cross files; exploratory",
            "base": BASE, "seed": SEED, "prompt": prompt, "pairs": pairs}


def main() -> None:
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    args = parser.parse_args()
    out = example(args.run_dir, load_yaml(args.config))
    path = results_dir(args.run_dir, MAIN, "h3") / "example.json"
    write_json(path, out)
    for p in out["pairs"]:
        print(f"{p['content_teacher']} rewritten by {p['rewriting_teacher']}: {p['source_words']} -> {p['rewrite_words']} words")
    print(f"-> {path}")


if __name__ == "__main__":
    main()
