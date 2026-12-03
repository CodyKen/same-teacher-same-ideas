"""Cross-fitted replication of the words that one teacher's students prefer on a prompt.

The decision rule and every setting are in the locked `main_marker_replication` config section. On the
H1 prompts, answers and word budgets (main_shared_teacher), each answer becomes the set of Snowball stems
of its tokens (lowercase letters only, at least min_token_length letters, no scikit-learn stopword). On
prompt p, for teacher a, stem w and base x,

    d_x = share of a's students' answers on x that use w  -  the same share for the other two teachers' students on x

with the three seeds of a base pooled. Each base h is held out in turn: a stem that is not masked is
selected for (p, a, h) if d_x >= select_min on both other bases, and its test value is d_h, measured on
students that no selection used. The masks remove the prompt's own stems and the global habits of every
teacher (top log-odds stems of its training answers against the other teachers'). Visibility compares the
same shares in the teachers' own test answers to p. Per-prompt sums and counts give ratio estimates, and
one prompt bootstrap gives all intervals.

Usage: python3 -m sameteacher.analysis.marker_replication
Result: runs/results/main/marker_replication/marker_replication.json
"""
import argparse
import re
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np
from nltk.stem.snowball import SnowballStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from sameteacher.analysis import main_shared_teacher as h1
from sameteacher.core.config import add_common_args, load_yaml, read_jsonl, write_json
from sameteacher.core.grid import all_reps
from sameteacher.core.lock import verify_lock
from sameteacher.core.paths import MAIN, prompts_path, results_dir, train_file
from sameteacher.core.text import clean
from sameteacher.eval.stats import bootstrap_means, percentile_interval

SECTION = "main_marker_replication"
TOKEN = re.compile(r"[a-z]+")
TEACHER = "teacher"
CLASSES = ("visible", "weak", "absent")
EPS = 1e-12  # shares are ratios of counts; compare thresholds without float round-off


# ---------------------------------------------------------------- words

class Stems:
    """Text -> frozenset of stems with the locked tokenizer, stopwords and stemmer."""

    def __init__(self, section: dict):
        if section["stopwords"] != "sklearn_english" or section["stemmer"] != "snowball_english":
            raise ValueError("Only sklearn_english stopwords and the snowball_english stemmer are implemented.")
        self.min_length = section["min_token_length"]
        self.stop = frozenset(ENGLISH_STOP_WORDS)
        self.stem = lru_cache(maxsize=None)(SnowballStemmer("english").stem)

    def tokens(self, text: str) -> list[str]:
        return [t for t in TOKEN.findall(text.lower()) if len(t) >= self.min_length and t not in self.stop]

    def __call__(self, text: str) -> frozenset:
        return frozenset(self.stem(t) for t in self.tokens(text))


def habits(counts: dict[str, Counter], top_k: int, prior: float) -> dict[str, list[str]]:
    """Per teacher, the top_k stems by log-odds z-score against the other teachers (Monroe et al. 2008).

    counts[t][w] is the number of t's training answers that use w. The informative Dirichlet prior is
    proportional to the pooled counts and sums to `prior`."""
    if top_k == 0:
        return {t: [] for t in counts}
    total = Counter()
    for c in counts.values():
        total.update(c)
    n_total = sum(total.values())
    out = {}
    for t, own in counts.items():
        n_own = sum(own.values())
        n_other = n_total - n_own
        scores = {}
        for w, both in total.items():
            alpha = prior * both / n_total
            y_own = own.get(w, 0)
            y_other = both - y_own
            delta = (np.log((y_own + alpha) / (n_own + prior - y_own - alpha))
                     - np.log((y_other + alpha) / (n_other + prior - y_other - alpha)))
            scores[w] = delta / np.sqrt(1 / (y_own + alpha) + 1 / (y_other + alpha))
        out[t] = sorted(scores, key=lambda w: (-scores[w], w))[:top_k]
    return out


# ---------------------------------------------------------------- one prompt

def group_counts(stem_sets: dict, bases, teachers) -> dict:
    """{(base, teacher) or (TEACHER, teacher): (Counter of answers using each stem, number of answers)};
    student seeds are pooled. stem_sets maps the H1 keys (base, teacher, seed) and (TEACHER, t) to lists."""
    out = {}
    for base in bases:
        for t in teachers:
            sets = [s for key, v in stem_sets.items() if len(key) == 3 and key[0] == base and key[1] == t for s in v]
            out[(base, t)] = (Counter(w for s in sets for w in s), len(sets))
    for t in teachers:
        sets = stem_sets[(TEACHER, t)]
        out[(TEACHER, t)] = (Counter(w for s in sets for w in s), len(sets))
    return out


def difference(groups: dict, where: str, teacher: str, others: list[str], w: str) -> float:
    """Share of `teacher`'s answers at `where` (a base or TEACHER) that use w, minus the pooled share of the others'."""
    count, n = groups[(where, teacher)]
    rest = [groups[(where, o)] for o in others]
    return count[w] / n - sum(c[w] for c, _ in rest) / sum(m for _, m in rest)


def visibility(v: float, visible_min: float) -> str:
    if v >= visible_min - EPS:
        return "visible"
    return "weak" if v > EPS else "absent"


def select(groups: dict, bases, teachers, mask: set, select_min: float, visible_min: float) -> list[dict]:
    """Every cross-fitted selection on one prompt, with its selection and test differences and visibility."""
    records = []
    for held in bases:
        chosen_on = [x for x in bases if x != held]
        for a in teachers:
            others = [t for t in teachers if t != a]
            candidates = set().union(*(groups[(x, a)][0].keys() for x in chosen_on)) - mask
            for w in sorted(candidates):
                d = [difference(groups, x, a, others, w) for x in chosen_on]
                if min(d) >= select_min - EPS:
                    v = difference(groups, TEACHER, a, others, w)
                    records.append({"held_out": held, "teacher": a, "stem": w, "d_select": float(np.mean(d)),
                                    "d_test": difference(groups, held, a, others, w), "v": v,
                                    "class": visibility(v, visible_min)})
    return records


def prompt_columns(records: list[dict], bases, teachers) -> dict:
    """Per-prompt sums and counts; every reported mean is a ratio of two column means."""
    cols = {}
    subsets = {"all": records} | {c: [r for r in records if r["class"] == c] for c in CLASSES}
    subsets |= {f"teacher {t}": [r for r in records if r["teacher"] == t] for t in teachers}
    subsets |= {f"held-out {b}": [r for r in records if r["held_out"] == b] for b in bases}
    for name, rows in subsets.items():
        cols[f"sum {name}"] = float(sum(r["d_test"] for r in rows))
        cols[f"n {name}"] = float(len(rows))
    cols["positive all"] = float(sum(r["d_test"] > 0 for r in records))
    cols["select all"] = float(sum(r["d_select"] for r in records))
    return cols


def derive(m: dict, bases, teachers) -> dict:
    """Ratio estimates from (resampled) column means; nan when a subset is empty."""
    def ratio(a, b):
        return m[a] / m[b] if m[b] > 0 else float("nan")
    out = {"mean d_test": ratio("sum all", "n all"), "share positive": ratio("positive all", "n all"),
           "mean d_select": ratio("select all", "n all")}
    for c in CLASSES:
        out[f"mean d_test {c}"] = ratio(f"sum {c}", f"n {c}")
        out[f"share {c}"] = ratio(f"n {c}", "n all")
    out["mean d_test visible - absent"] = out["mean d_test visible"] - out["mean d_test absent"]
    out |= {f"mean d_test teacher {t}": ratio(f"sum teacher {t}", f"n teacher {t}") for t in teachers}
    out |= {f"mean d_test held-out {b}": ratio(f"sum held-out {b}", f"n held-out {b}") for b in bases}
    return out


def summarize(columns: dict, bases, teachers, section: dict) -> dict:
    point, draws = bootstrap_means({k: np.asarray(v) for k, v in columns.items()}, section["bootstrap"], section["bootstrap_seed"])
    estimate, sampled = derive(point, bases, teachers), [derive(d, bases, teachers) for d in draws]
    return {k: dict(zip(("estimate", "ci_low", "ci_high"), (v, *percentile_interval([s[k] for s in sampled], section["ci_level"]))))
            for k, v in estimate.items()}


def reading(summary: dict, key: str = "mean d_test") -> str:
    return "REPLICATES" if summary[key]["ci_low"] > 0 else "NOT_REPLICATED"


# ---------------------------------------------------------------- data

def training_counts(run_dir, cfg, stems: Stems) -> tuple[dict, dict]:
    """{teacher: Counter of training answers using each stem} over all main-grid draws, and answer counts."""
    main = cfg["main_grid"]
    counts, answers = {}, {}
    for t in main["teachers"]:
        c, n = Counter(), 0
        for rep in all_reps(main):
            for row in read_jsonl(train_file(run_dir, t, rep)):
                c.update(stems(clean(row["response"])))
                n += 1
        counts[t], answers[t] = c, n
    return counts, answers


def surface(stems: Stems, texts: list[str], stem: str) -> str:
    """The most frequent token with this stem in the texts, for readable examples."""
    forms = Counter(t for text in texts for t in stems.tokens(text) if stems.stem(t) == stem)
    return forms.most_common(1)[0][0] if forms else stem


def run_selection(by_prompt: dict, prompt_masks: dict, habit_mask: set, prompts, bases, teachers, section) -> dict:
    return {pid: select(by_prompt[pid], bases, teachers, prompt_masks[pid] | habit_mask,
                        section["select_min"], section["visible_min"]) for pid in prompts}


def analyze(run_dir, cfg) -> dict:
    section, main = cfg[SECTION], cfg["main_grid"]
    bases, teachers = list(main["bases"]), list(main["teachers"])
    stems = Stems(section)
    texts, index, prompts, budgets = h1.build_texts(run_dir, cfg)
    sets = [stems(t) for t in texts]
    keys_of = defaultdict(dict)
    for (pid, key), rows in index.items():
        keys_of[pid][key] = [sets[i] for i in rows]
    by_prompt = {pid: group_counts(keys_of[pid], bases, teachers) for pid in prompts}
    prompt_text = {r["prompt_id"]: r["prompt"] for r in read_jsonl(prompts_path(run_dir, main["test_split"]))}
    prompt_masks = {pid: set(stems(prompt_text[pid])) for pid in prompts}

    counts, answers = training_counts(run_dir, cfg, stems)
    out = {"note": "cross-fitted replication of the stems one teacher's students prefer; state from the locked section",
           "prompts": len(prompts), "training_answers": answers}
    results = {}
    for k in [section["habit_top_k"], *section["habit_sensitivity"]]:
        habit = habits(counts, k, section["habit_prior"])
        selected = run_selection(by_prompt, prompt_masks, set().union(*habit.values()), prompts, bases, teachers, section)
        columns = defaultdict(list)
        for pid in prompts:
            for name, value in prompt_columns(selected[pid], bases, teachers).items():
                columns[name].append(value)
        summary = summarize(columns, bases, teachers, section)
        results[k] = {"habits": habit, "selected": selected, "summary": summary,
                      "selections": int(sum(len(v) for v in selected.values())),
                      "prompts_with_selection": int(sum(bool(v) for v in selected.values()))}

    primary = results[section["habit_top_k"]]
    summary = primary["summary"]
    out |= {"state": reading(summary), "class_readings": {c: reading(summary, f"mean d_test {c}") for c in CLASSES},
            "selections": primary["selections"], "prompts_with_selection": primary["prompts_with_selection"],
            "habit_top_k": section["habit_top_k"], "habits": primary["habits"], **summary}
    out["habit_sensitivity"] = {
        str(k): {"selections": results[k]["selections"], "prompts_with_selection": results[k]["prompts_with_selection"],
                 "state": reading(results[k]["summary"]),
                 **{q: results[k]["summary"][q] for q in ("mean d_test", *(f"mean d_test {c}" for c in CLASSES),
                                                         *(f"share {c}" for c in CLASSES))}}
        for k in section["habit_sensitivity"]}

    flat = [(pid, r) for pid, rows in primary["selected"].items() for r in rows]
    flat.sort(key=lambda x: (-x[1]["d_select"], x[0], x[1]["teacher"], x[1]["stem"], x[1]["held_out"]))
    examples = []
    for pid, r in flat[:section["examples_k"]]:
        own = [texts[i] for key, rows in index.items() if key[0] == pid and len(key[1]) == 3 and key[1][1] == r["teacher"] for i in rows]
        examples.append({"prompt_id": pid, "prompt": prompt_text[pid], "word": surface(stems, own, r["stem"]), **r})
    out["examples"] = examples
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    for name in ("main_grid", h1.SECTION, SECTION):
        verify_lock(cfg, args.run_dir, name)
    result = analyze(args.run_dir, cfg)
    path = results_dir(args.run_dir, MAIN, "marker_replication") / "marker_replication.json"
    write_json(path, result)
    print(f"state {result['state']}; {result['selections']} selections on {result['prompts_with_selection']} of {result['prompts']} prompts")
    for key, v in result.items():
        if isinstance(v, dict) and "ci_low" in v:
            print(f"{key:36s} {v['estimate']:+.4f} [{v['ci_low']:+.4f}, {v['ci_high']:+.4f}]")
    for k, row in result["habit_sensitivity"].items():
        e = row["mean d_test"]
        print(f"habit_top_k {k}: {row['state']} {row['selections']} selections, mean d_test {e['estimate']:+.4f} [{e['ci_low']:+.4f}, {e['ci_high']:+.4f}]")
    print(f"-> {path}")


if __name__ == "__main__":
    main()
