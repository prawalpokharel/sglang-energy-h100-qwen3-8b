"""Figure: measured decode power by batch size against the board power limit.

    python plot_decode_power.py SUMMARY_JSON OUT_PNG
"""

import json
import statistics
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURFACE, TEXT, TEXT_2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
# Blue, orange and green stay distinguishable under common colour-vision deficiencies.
SERIES = {512: ("#2a78d6", "o"), 2048: ("#eb6834", "s"), 8192: ("#1baf7a", "D")}
# Label offsets in points, placed by eye so labels clear the other markers.
LABEL_AT = {512: ((7, -13), "left"), 2048: ((-10, 5), "right"), 8192: ((7, 0), "left")}


def main():
    with open(sys.argv[1]) as f:
        summary = json.load(f)
    limit = summary["power_limit_w"]
    idle = summary["idle_power_w"]["idle"]
    by_ctx = defaultdict(lambda: defaultdict(list))
    others = defaultdict(list)
    for w in summary["windows"]:
        if w["ctx"] in SERIES:
            by_ctx[w["ctx"]][w["batch"]].append(w["avg_power_w"])
        else:
            others[(w["batch"], w["ctx"])].append(w["avg_power_w"])

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=200, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)

    ax.axhline(limit, color=TEXT_2, lw=1.2, ls=(0, (5, 3)), zorder=1)
    ax.text(1, limit + 12, f"{limit:.0f} W power limit (what TDP × time assumes)",
            color=TEXT_2, fontsize=9, va="bottom")
    ax.axhline(idle, color=MUTED, lw=1.0, ls=(0, (1, 2)), zorder=1)
    ax.text(1, idle + 10, f"idle {idle:.0f} W", color=MUTED, fontsize=9, va="bottom")

    for ctx, (color, marker) in SERIES.items():
        points = sorted((b, statistics.mean(v)) for b, v in by_ctx[ctx].items())
        if not points:
            continue
        xs, ys = zip(*points, strict=True)
        ax.plot(xs, ys, color=color, lw=2, marker=marker, ms=6, mec=SURFACE, mew=1.5,
                label=f"context {ctx}", zorder=3)
        offset, align = LABEL_AT[ctx]
        ax.annotate(f"ctx {ctx}", (xs[-1], ys[-1]), xytext=offset, textcoords="offset points",
                    color=TEXT_2, fontsize=9, va="center", ha=align)
    if others:
        pts = [(b, statistics.mean(v)) for (b, _), v in others.items()]
        ax.scatter(*zip(*pts, strict=True), color=MUTED, marker="^", s=30, zorder=2,
                   label="other contexts (128–3072)")

    # The headline: the gap at batch 1, where the shortcut is furthest off.
    b1 = statistics.mean(by_ctx[512][1])
    ax.annotate("", xy=(1.0, limit), xytext=(1.0, b1),
                arrowprops={"arrowstyle": "<->", "color": TEXT, "lw": 1})
    ax.text(1.12, (limit + b1) / 2, f"{limit / b1:.1f}× overestimate\nat batch 1",
            color=TEXT, fontsize=9, va="center")

    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 4, 16, 64, 128, 256], labels=["1", "4", "16", "64", "128", "256"])
    ax.set_xlim(0.8, 400)
    ax.set_ylim(0, limit * 1.12)
    ax.set_xlabel("Decode batch size (concurrent requests)", color=TEXT_2)
    ax.set_ylabel("Average board power (W)", color=TEXT_2)
    model, device = summary["model"].split("/")[-1], summary["device"].replace("NVIDIA ", "")
    ax.set_title(f"{model} decode on one {device}", color=TEXT, loc="left", fontsize=11, fontweight="bold")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.tick_params(colors=TEXT_2, length=0)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.22), frameon=False, fontsize=9, labelcolor=TEXT_2)
    fig.text(0.01, 0.01, f"SGLang, 20 s plateaus, NVML energy counter. Run {summary['run_id']}.",
             color=MUTED, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(sys.argv[2], facecolor=SURFACE)
    print(f"wrote {sys.argv[2]}")


if __name__ == "__main__":
    main()
