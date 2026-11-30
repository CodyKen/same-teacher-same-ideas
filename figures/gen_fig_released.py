"""Figure 2: released models distilled from one teacher answer more alike, and stay as close as their bases.

(a) From runs/results/main/stretch/released.json (98 of the first 100 test prompts, 20 samples per model, the
answer after the reasoning capped at 150 words, one word budget per prompt with a median of 136): energy distance between DeepSeek-R1-Distill-Qwen-7B and DeepSeek-R1-Distill-Llama-8B
(same distillation source) and between Qwen2.5-7B-Instruct and Llama-3.1-Tulu-3-8B (other developers), as written and
rewritten by gpt-oss-120b.
(b) From runs/results/main/stretch/released_untuned.json (96 prompts, one common word budget per prompt, median 58
words): each released pair (marker) in front of the untuned bases it starts from (grey tick on a pale grey band, the
bases' interval), with an arrow from the bases' estimate to the pair's interval where the pair moved; the number is
the change Delta = d - U. Error bars are 95%
prompt-bootstrap intervals. Both panels share the x axis, so only (b) labels it, and the key above (a) serves both.
"""
import matplotlib.pyplot as plt

from figures.style import (COLUMN, MID, PALE, STAGE, TICK, VALUE, ci, intervals, panel_title, result, save,
                           setup)

ROWS = [("d shared", "the two R1 distills"), ("d other pair", "Qwen2.5-Instruct\nand Tülu 3")]
PAIRS = [("r1", "the two R1 distills"), ("other", "Qwen2.5-Instruct\nand Tülu 3")]
W, H = COLUMN, 1.90
LEFT, WIDTH, HEIGHT = 1.06, 1.78, 0.515   # inches; both panels share the x scale
AX_A = (LEFT, 1.205, WIDTH, HEIGHT)       # left, bottom, width, height in inches
AX_B = (LEFT, 0.37, WIDTH, HEIGHT)
TITLE_X = -(LEFT - 0.034) / WIDTH         # panel titles start 0.034 in from the left edge of the figure
XMAX, DY = 0.34, 0.2
MS = {"written": 4.2, "rewritten": 3.9}
BAND = dict(color=PALE, lw=3.0, solid_capstyle="butt", zorder=1)   # the untuned bases' interval
BASE_TICK = dict(ls="none", marker="|", color=MID, ms=6.0, mew=1.1, zorder=2)   # their estimate


def axes(fig, box):
    return fig.add_axes([box[0] / W, box[1] / H, box[2] / W, box[3] / H])


def frame(ax, y, labels, xlabels=True):
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=TICK, linespacing=1.05)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.tick_params(axis="x", labelbottom=xlabels)
    ax.set_ylim(min(y) - 0.5, max(y) + 0.5)
    ax.set_xlim(0, XMAX)
    ax.set_xticks([0, 0.1, 0.2, 0.3])
    ax.grid(axis="y", visible=False)


def stage_handles():
    return [plt.Line2D([], [], ls="none", marker=STAGE[s]["marker"], mfc=STAGE[s]["face"], mec=STAGE[s]["color"],
                       mew=0.9, ms=MS[s]) for s in ("written", "rewritten")]


def value(ax, x, y, text, stage):
    ax.text(x + 0.006, y, text, ha="left", va="center", fontsize=VALUE, color=STAGE[stage]["color"])


def panel_a(ax, rel):
    y = [1.0, 0.0]
    for stage, dy in (("written", DY), ("rewritten", -DY)):
        vals = [ci(rel[f"{stage} {key}"]) for key, _ in ROWS]
        intervals(ax, vals, [yy + dy for yy in y], stage, ms=MS[stage])
        for (e, _, top), yy in zip(vals, y):
            value(ax, top, yy + dy, f"{e:.3f}", stage)
    frame(ax, y, [lab for _, lab in ROWS], xlabels=False)
    # The key of both panels, on the title line at the right, raised by the title's 4 pt pad.
    ax.legend(stage_handles(), ["as written", "rewritten"], loc="lower right",
              bbox_to_anchor=(1.0, 1.0 + 4 / 72 / HEIGHT), ncol=2,
              handletextpad=0.25, borderaxespad=0.0, borderpad=0.0, columnspacing=1.0, handlelength=0.9)
    panel_title(ax, "a", "median budget 136 words", x=TITLE_X)


def panel_b(ax, base):
    y = [1.0, 0.0]
    for stage, dy in (("written", DY), ("rewritten", -DY)):
        for (name, _), yy in zip(PAIRS, y):
            u, d = ci(base[f"{stage} U {name}"]), ci(base[f"{stage} d {name}"])
            change = base[f"{stage} change {name}"]["estimate"]
            ax.plot([u[1], u[2]], [yy + dy] * 2, **BAND)
            ax.plot([u[0]], [yy + dy], **BASE_TICK)
            # The arrow runs from the bases' estimate to the near end of the pair's interval, so it
            # never overlaps the interval itself; it is drawn only where the interval clears the bases.
            near = d[1] if d[0] > u[0] else d[2]
            if abs(near - u[0]) > 0.02 and (near - u[0]) * (d[0] - u[0]) > 0:
                ax.annotate("", xy=(near, yy + dy), xytext=(u[0], yy + dy), zorder=2,
                            arrowprops=dict(arrowstyle="-|>", color=STAGE[stage]["color"], lw=0.7,
                                            shrinkA=2.5, shrinkB=1.5, mutation_scale=5.5))
            intervals(ax, [d], [yy + dy], stage, ms=MS[stage])
            value(ax, max(u[2], d[2]), yy + dy, "$\\Delta$ " + f"{change:+.3f}".replace("-", "−"), stage)
    frame(ax, y, [lab for _, lab in PAIRS])
    ax.set_xlabel("Energy distance between two models")
    panel_title(ax, "b", "$\\Delta$ from untuned bases (grey), median budget 58 words", x=TITLE_X)


def main():
    setup()
    fig = plt.figure(figsize=(W, H))
    panel_a(axes(fig, AX_A), result("stretch", "released.json"))
    panel_b(axes(fig, AX_B), result("stretch", "released_untuned.json"))
    return save(fig, "released", COLUMN)


if __name__ == "__main__":
    print(main())
