"""LaTeX rows of the paper's tables, read from the result summaries so that no number is typed by hand.

  python3 -m figures.make_tables      ->  paper/tables/{h1_h2,robustness,h3,markers,categories,untuned,second_stage,diversity,mixed}.tex
"""
import json

from figures.style import RESULTS, ROOT

OUT = ROOT / "paper" / "tables"


def load(*parts):
    return json.loads(RESULTS.joinpath(*parts).read_text())


def num(x, digits=2):
    s = f"{x:.{digits}f}"
    if float(s) == 0:
        s = s.lstrip("-")  # no minus sign on a value that rounds to zero
    return s.replace("-", "$-$")


def est_ci(e, scale=1.0, digits=2):
    return (f"{num(e['estimate'] * scale, digits)} {{\\scriptsize[{num(e['ci_low'] * scale, digits)}, "
            f"{num(e['ci_high'] * scale, digits)}]}}")


ROWS = [("pooled", "All pairs"), ("teacher deepseek-gemma", "DeepSeek--Gemma"), ("teacher deepseek-glm", "DeepSeek--GLM"),
        ("teacher gemma-glm", "Gemma--GLM"), ("base X-Y", "Qwen--Olmo"), ("base X-Z", "Qwen--SmolLM3"),
        ("base Y-Z", "Olmo--SmolLM3")]


def h1_h2():
    h1 = load("shared_teacher", "h1.json")
    h2 = load("style_norm", "h2.json")
    l2 = load("style_norm", "h2_second_rewriter.json")
    lines = []
    for key, label in ROWS:
        if key == "teacher deepseek-gemma":
            lines.append("\\midrule\n\\multicolumn{6}{l}{\\textit{Teacher pair}} \\\\")
        if key == "base X-Y":
            lines.append("\\midrule\n\\multicolumn{6}{l}{\\textit{Base pair}} \\\\")
        pair = key.split(" ", 1)[1] if key.startswith("teacher") else None
        dist = num(h1["teacher_reference"][pair]["estimate"]) if pair else "--"
        cells = [label, dist, est_ci(h1[key]["S"], 100), est_ci(h1[key]["carryover"]),
                 est_ci(h2[key]["R"]), est_ci(l2[key]["R second"])]
        lines.append(" & ".join(cells) + " \\\\")
    return "\n".join(lines) + "\n"


def robustness():
    b1, t1 = (load("shared_teacher", f) for f in ("robustness__bge-small-en-v1.5.json", "robustness__tfidf.json"))
    b2, t2 = (load("robustness", f) for f in ("h2__bge-small-en-v1.5.json", "h2__tfidf.json"))
    lines = []
    for key, label in ROWS:
        if key in ("teacher deepseek-gemma", "base X-Y"):
            lines.append("\\midrule")
        cells = [label] + [num(d[key][q]["estimate"]) for d, q in ((b1, "carryover"), (t1, "carryover"),
                                                                    (b2, "R"), (t2, "R"))]
        lines.append(" & ".join(cells) + " \\\\")
    return "\n".join(lines) + "\n"


def position(e):
    """The H3 index i, +1 at the source teacher's students and -1 at the rewriting teacher's, as the position
    (1 - i) / 2 between them: 0 at the source teacher's students, 1 at the rewriting teacher's."""
    return {"estimate": (1 - e["estimate"]) / 2, "ci_low": (1 - e["ci_high"]) / 2, "ci_high": (1 - e["ci_low"]) / 2}


def stacked(e, digits=2):
    """Estimate over its interval, for narrow columns."""
    return (f"\\makecell{{{num(e['estimate'], digits)}\\\\[-1pt]{{\\scriptsize[{num(e['ci_low'], digits)}, "
            f"{num(e['ci_high'], digits)}]}}}}")


def h3():
    h = load("h3", "h3.json")
    rows = [("cross deepseek in gemma", "\\makecell[l]{DeepSeek's answers,\\\\rewritten by Gemma}"),
            ("cross gemma in deepseek", "\\makecell[l]{Gemma's answers,\\\\rewritten by DeepSeek}"),
            ("cross pooled", "\\makecell[l]{Both directions}"),
            ("self pooled", "\\makecell[l]{Each teacher's own\\\\answers, rewritten by it}")]
    lines = []
    for key, label in rows:
        if key in ("cross pooled", "self pooled"):
            lines.append("\\midrule")
        cells = [label] + [stacked(position(h[f"{m} {key}"])) for m in ("normalized", "length", "formatting")]
        lines.append(" & ".join(cells) + " \\\\")
    return "\n".join(lines) + "\n"


def markers():
    m = load("qualitative", "markers.json")["markers"]
    lines = []
    order = [("frames the island as an ecosystem", "gemma"), ("says a sword would transform Tracer", "gemma"),
             ("funds the island through tourism", "gemma"), ("blames unexpanded glob patterns", "deepseek")]
    labels = {"frames the island as an ecosystem": "Dog island as an ecosystem",
              "says a sword would transform Tracer": "A sword transforms Tracer",
              "funds the island through tourism": "Island funded by tourism",
              "blames unexpanded glob patterns": "Unexpanded glob patterns"}
    names = {"gemma": "Gemma", "deepseek": "DeepSeek"}
    for i, (name, teacher) in enumerate(order):
        if i == 2:
            lines.append("\\midrule\n\\multicolumn{4}{l}{\\textit{A detail in the teacher's own answers}} \\\\")
        s = m[name]["shares"]
        others = [t for t in ("deepseek", "gemma", "glm") if t != teacher]
        other_students = max(s[f"{b} {t}"] for b in "XYZ" for t in others)
        pct = lambda v: f"{100 * v:.0f}"
        cells = [f"{labels[name]} ({names[teacher]})", pct(s[f"teacher {teacher}"]),
                 " / ".join(pct(s[f"{b} {teacher}"]) for b in "XYZ"), f"$\\leq${pct(other_students)}"]
        lines.append(" & ".join(cells) + " \\\\")
    return "\n".join(lines) + "\n"


def categories():
    c = load("qualitative", "categories.json")["categories"]
    lines = []
    for name, e in c.items():
        short = {"Creative Content Generation": "Creative writing", "Analytical and Interpretive Questions": "Analytical",
                 "Speculative and Hypothetical Scenarios": "Speculative", "Concept Explanations": "Concept explanation",
                 "Recommendations": "Recommendations", "Problem Solving": "Problem solving", "other": "Other (11 kinds)"}
        label = short[name]
        lines.append(" & ".join([label, str(e["h1_prompts"]), est_ci(e["S"], 100), est_ci(e["R"])]) + " \\\\")
    return "\n".join(lines) + "\n"


def untuned():
    u = load("extra", "untuned.json")
    lines = []
    for pair, label in (("X-Y", "Qwen--Olmo"), ("X-Z", "Qwen--SmolLM3"), ("Y-Z", "Olmo--SmolLM3")):
        cells = [label]
        for stage in ("written", "rewritten"):
            cells += [num(u[f"{stage} U {pair}"]["estimate"], 3), num(u[f"{stage} G same {pair}"]["estimate"], 3),
                      est_ci(u[f"{stage} U - G same {pair}"], digits=3)]
        lines.append(" & ".join(cells) + " \\\\")
    cells = ["All pairs"]
    for stage in ("written", "rewritten"):
        cells += [num(u[f"{stage} U"]["estimate"], 3), num(u[f"{stage} G same"]["estimate"], 3),
                  est_ci(u[f"{stage} U - G same"], digits=3)]
    lines.append("\\midrule\n" + " & ".join(cells) + " \\\\")
    return "\n".join(lines) + "\n"


SECOND_ROWS = [("before", "None", None, None), ("after600", "Same prompts", 4938, 600),
               ("same150", "Same prompts", 4938, 150), ("new150", "New prompts", 2816, 150),
               ("new50", "New prompts", 2816, 50)]
BATCH = 16  # examples per training step (Table 3)


def second_stage():
    r = load("stretch", "second_stage.json")
    lines = []
    for key, label, prompts, steps in SECOND_ROWS:
        if key == "before":
            cells = [label, "--", "--", "--", est_ci(r[f"written S {key}"], 100), "--", "--"]
        else:
            cells = [label, f"{prompts:,}", str(steps), f"{steps * BATCH:,}", est_ci(r[f"written S {key}"], 100)]
            cells += [est_ci(r[f"{stage} P {key}"], 100, 1) for stage in ("written", "rewritten")]
        cells += [num(r[f"written {q} {key}"]["estimate"], 3) for q in ("T", "G", "H")]
        lines.append(" & ".join(cells) + " \\\\")
    cells = ["Human-data students"] + ["--"] * 7 + [num(r["written G human"]["estimate"], 3), "--"]
    lines.append("\\midrule\n" + " & ".join(cells) + " \\\\")
    return "\n".join(lines) + "\n"


DIVERSITY_ROWS = [("untuned base", "Untuned bases"), ("teacher students", "Teacher students"),
                  ("human-data students", "Human-data students"), ("teachers", "Teachers"), None,
                  ("teacher students - untuned", "Teacher students $-$ untuned base"),
                  ("teacher students - human", "Teacher students $-$ human-data students"),
                  ("human-data students - untuned", "Human-data students $-$ untuned base"), None,
                  ("second-stage parents", "Before the later stage"),
                  ("second stage new150", "After 150 steps on new prompts"),
                  "After the later stage $-$ human-data students",
                  ("second stage after600 - human", "\\quad 600 steps, same prompts"),
                  ("second stage same150 - human", "\\quad 150 steps, same prompts"),
                  ("second stage new150 - human", "\\quad 150 steps, new prompts"),
                  ("second stage new50 - human", "\\quad 50 steps, new prompts")]


def diversity():
    r = load("diversity", "diversity.json")
    lines = []
    for row in DIVERSITY_ROWS:
        if row is None:
            lines.append("\\midrule")
            continue
        if isinstance(row, str):
            lines.append(f"\\multicolumn{{4}}{{@{{}}l}}{{{row}}} \\\\")
            continue
        key, label = row
        cells = [label]
        for measure in ("spread written", "spread rewritten", "distinct2 written"):
            e = r.get(f"{measure} | {key}")
            cells.append(est_ci(e, digits=3) if e else "--")
        lines.append(" & ".join(cells) + " \\\\")
    return "\n".join(lines) + "\n"


MIXED_ROWS = [("single", "One teacher"), ("mixed", "Mix of three teachers"), ("virtual", "Exact mixture (no model)"),
              ("human", "Human-data students"), ("untuned", "Untuned bases"),
              "After a later stage on human answers",
              ("after600", "\\quad 600 steps, same prompts"), ("same150", "\\quad 150 steps, same prompts"),
              ("new150", "\\quad 150 steps, new prompts"), ("new50", "\\quad 50 steps, new prompts")]


def mixed():
    """H, spread and G of each group at one word budget, then the share of each gap that the mix closes."""
    r = load("mixed_teacher", "mixed_teacher.json")
    get = lambda key: r.get(f"written {key}")
    lines = []
    for row in MIXED_ROWS:
        if isinstance(row, str):
            lines.append(f"\\multicolumn{{4}}{{@{{}}l}}{{{row}}} \\\\")
            continue
        key, label = row
        h = "--" if key in ("human", "untuned") else est_ci(get(f"H {key}"), digits=3)
        g = est_ci(get("U" if key == "untuned" else f"G {key}"), digits=3)
        lines.append(" & ".join([label, h, est_ci(get(f"spread {key}"), digits=3), g]) + " \\\\")
    lines.append("\\midrule")
    lines.append("\\multicolumn{4}{@{}l}{Share of the gap to the human-data students closed (\\%), and $G$ minus that of one "
                 "teacher} \\\\")
    for key, label in (("mixed", "\\quad Mix of three teachers"), ("virtual", "\\quad Exact mixture")):
        cells = [label, est_ci(get(f"c_H {key}"), scale=100, digits=1), est_ci(get(f"c_spread {key}"), scale=100, digits=1),
                 est_ci(get(f"G {key} - single"), digits=3)]
        lines.append(" & ".join(cells) + " \\\\")
    return "\n".join(lines) + "\n"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in (("h1_h2", h1_h2), ("robustness", robustness), ("h3", h3), ("markers", markers),
                     ("categories", categories), ("untuned", untuned), ("second_stage", second_stage),
                     ("diversity", diversity), ("mixed", mixed)):
        (OUT / f"{name}.tex").write_text(f"% generated by figures/make_tables.py; do not edit\n{fn()}")
        print(OUT / f"{name}.tex")


if __name__ == "__main__":
    main()
