"""Descriptive statistics of the word-budget cut that H1 and H2 apply (no decision rule, so no lock).

For the H1 student answers (main_shared_teacher's prompts and cleaned texts, one budget per prompt
from all compared groups) this reports how many answers the cut to the first `budget` words
shortens, how many of the shortened answers then end inside a sentence, and the mean share of an
answer's words that the cut keeps for each teacher's students. For the uncut texts of H1 (students
and teachers) and H2 (written and rewritten) it reports the share longer than the embedder's
maximum sequence length, which the `full` cut of main_cut_robustness relies on.

Usage: python3 -m sameteacher.analysis.cut_stats
Result: runs/results/main/robustness/cut_stats.json
"""
import argparse
import re

import numpy as np
from transformers import AutoTokenizer

from sameteacher.analysis import main_shared_teacher as h1
from sameteacher.analysis.cut_robustness import h1_groups, h2_groups
from sameteacher.core.config import add_common_args, load_yaml, write_json
from sameteacher.core.lock import verify_lock
from sameteacher.core.paths import MAIN, results_dir
from sameteacher.core.text import common_word_budget, first_words
from sameteacher.style_norm import main_retention as h2

SENTENCE_FINAL = re.compile(r"[.!?][\"')\]]*$")


def budget_stats(groups_by_prompt: dict, min_words: int, teachers) -> dict:
    """Shortened share, mid-sentence share of the shortened, and mean kept share per teacher (students only)."""
    shortened, mid, kept = 0, 0, {t: [] for t in teachers}
    total = 0
    for groups in groups_by_prompt.values():
        budget = common_word_budget(list(groups.values()), min_words)
        for key, texts in groups.items():
            if key[0] == "teacher":
                continue
            for text in texts:
                words = len(text.split())
                total += 1
                kept[key[1]].append(min(words, budget) / words)
                if words > budget:
                    shortened += 1
                    mid += not SENTENCE_FINAL.search(first_words(text, budget))
    return {"student_answers": total, "shortened": shortened / total, "mid_sentence_of_shortened": mid / shortened,
            "mean_share_of_words_kept": {t: float(np.mean(v)) for t, v in kept.items()}}


def long_share(texts: list[str], tokenizer, limit: int) -> dict:
    lengths = np.array([len(ids) for ids in tokenizer(texts, add_special_tokens=True)["input_ids"]])
    return {"texts": len(texts), "share_above_limit": float(np.mean(lengths > limit)),
            "p95_tokens": float(np.percentile(lengths, 95))}


def main() -> None:
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    for name in ("main_grid", h1.SECTION, h2.SECTION):
        verify_lock(cfg, args.run_dir, name)
    embedder = cfg[h1.SECTION]["embedder"]
    tokenizer = AutoTokenizer.from_pretrained(embedder)
    limit = 384   # all-mpnet-base-v2 reads at most 384 tokens
    groups1 = h1_groups(args.run_dir, cfg)
    groups2, _ = h2_groups(args.run_dir, cfg)
    out = {
        "note": "descriptive statistics of the word-budget cut of H1 and H2; no state",
        "embedder": embedder,
        "max_tokens": limit,
        "h1_prompts": len(groups1),
        "h1_cut": budget_stats(groups1, cfg[h1.SECTION]["min_words"], cfg["main_grid"]["teachers"]),
        "h1_full_texts": long_share([t for g in groups1.values() for v in g.values() for t in v], tokenizer, limit),
        "h2_prompts": len(groups2),
        "h2_full_texts": long_share([t for g in groups2.values() for v in g.values() for t in v], tokenizer, limit),
    }
    path = results_dir(args.run_dir, MAIN, "robustness") / "cut_stats.json"
    write_json(path, out)
    print(out)
    print(f"-> {path}")


if __name__ == "__main__":
    main()
