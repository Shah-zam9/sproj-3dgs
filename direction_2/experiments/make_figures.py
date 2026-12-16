"""Turn the saved results into three figures, one point each.

Run the experiments first -- this script reads results/*.json and does not
recompute anything, so the figures can never disagree with the numbers.

    figures/fig1_no_peak.png              exp1  -- the hypothesis we dropped
    figures/fig2_spread_vs_accuracy.png   exp2  -- the result we kept
    figures/fig3_ordered_vs_unordered.png exp1b -- why the first one failed

Colours come from a validated categorical palette (checked for colour-vision
separation), assigned in fixed order. Every figure carries a legend, and the
numbers behind it are in the JSON next door.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
FIGURES = os.path.join(ROOT, "figures")

# --- validated categorical palette, fixed order ----------------------------
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac")
INK, INK_SOFT, GRID = "#191919", "#666666", "#e4e4e4"

# Our rule is always slot 1. Colour follows the rule, never its rank.
RULE_STYLE = {
    "most_spread":     (BLUE,    "o", "Spread of viewing directions (ours)"),
    "oracle":          (ORANGE,  "s", "Told the right answer in advance"),
    "random":          (AQUA,    "^", "Picked at random"),
    "evenly_spaced":   (YELLOW,  "D", "Every Nth photo"),
    "most_coverage":   (MAGENTA, "v", "Most of the scene covered"),
    "greedy_facility": (INK_SOFT, "P", "Facility location (greedy)"),
}


def _style(ax, xlabel, ylabel, title, subtitle=None):
    ax.set_facecolor("white")
    ax.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_SOFT, labelsize=9, length=0)
    ax.set_xlabel(xlabel, color=INK_SOFT, fontsize=10)
    ax.set_ylabel(ylabel, color=INK_SOFT, fontsize=10)
    if title:
        ax.set_title(title, color=INK, fontsize=12, fontweight="bold",
                     loc="left", pad=26 if subtitle else 8)
    if subtitle:
        ax.text(0, 1.015, subtitle, transform=ax.transAxes, color=INK_SOFT,
                fontsize=9.5, va="bottom")


def _legend(ax, **kw):
    leg = ax.legend(frameon=False, fontsize=9.5, labelcolor=INK, **kw)
    return leg


# ===========================================================================
# Figure 1 -- no peak
# ===========================================================================

def fig1_no_peak():
    with open(os.path.join(RESULTS, "exp1_budget_sweep.json")) as f:
        data = json.load(f)
    block = data["part_a_single_scene"]["realistic|bias1"]
    budgets = np.array(block["budgets"])

    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=200)
    for rule in ("most_spread", "oracle", "random", "evenly_spaced",
                 "most_coverage"):
        colour, marker, label = RULE_STYLE[rule]
        mu = np.array(block["curves"][f"{rule}|mean"]["mean"])
        ax.plot(budgets, mu, color=colour, linewidth=2.0, marker=marker,
                markersize=5.5, markeredgecolor="white", markeredgewidth=1.0,
                label=label, zorder=3)

    all_photos = np.array(block["curves"]["random|mean"]["mean"])[-1]
    ax.axhline(all_photos, color=INK_SOFT, linewidth=1.2, linestyle=(0, (4, 3)),
               zorder=2)
    ax.text(budgets[-1], all_photos + 0.016,
            f"using all {budgets[-1]} photos = {all_photos:.3f}",
            color=INK_SOFT, fontsize=9, ha="right")

    _style(ax, "Number of photos labelled",
           "Objects retrieved correctly",
           "The hypothesis we dropped: no budget beats using everything",
           f"Accuracy climbs and flattens. "
           f"{block['contamination']:.0%} of readings wrong, 24 objects.")
    ax.set_ylim(0, 0.92)
    ax.set_xlim(0, budgets[-1] + 4)
    _legend(ax, loc="lower right")

    out = os.path.join(FIGURES, "fig1_no_peak.png")
    fig.tight_layout()
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    print(f"  wrote {out}")


# ===========================================================================
# Figure 2 -- the result we kept
# ===========================================================================

def fig2_spread_vs_accuracy():
    with open(os.path.join(RESULTS, "exp2_selector_comparison.json")) as f:
        data = json.load(f)
    rows = data["rows"]

    fig, ax = plt.subplots(figsize=(8.2, 5.2), dpi=200)

    order = ["most_spread", "oracle", "random", "evenly_spaced",
             "most_coverage", "greedy_facility"]
    for rule in order:
        if rule not in rows:
            continue
        colour, marker, label = RULE_STYLE[rule]
        r = rows[rule]
        ax.scatter(r["spread"], r["accuracy"], s=190, color=colour,
                   marker=marker, edgecolor="white", linewidth=1.6, zorder=4,
                   label=label)

    # Direct labels in text ink; the coloured mark carries identity.
    offsets = {
        "most_spread":   (0.0, 0.030),
        "oracle":        (0.035, 0.004),
        "random":        (0.0, -0.040),
        "evenly_spaced": (-0.012, 0.030),
        "most_coverage": (0.035, -0.004),
        "greedy_facility": (0.0, 0.030),
    }
    for rule in order:
        if rule not in rows:
            continue
        r = rows[rule]
        dx, dy = offsets[rule]
        ha = "left" if dx > 0 else ("right" if dx < 0 else "center")
        ax.annotate(f"{r['accuracy']:.3f}",
                    (r["spread"] + dx, r["accuracy"] + dy),
                    color=INK, fontsize=9.5, ha=ha, va="center",
                    fontweight="bold")

    _style(ax, "Spread of the chosen photos' viewing directions  "
               "(0 = all from one spot, 1 = all the way round)",
           "Objects retrieved correctly",
           "The result we kept: spread predicts accuracy, coverage does not",
           f"Budget {data['budget']} photos out of "
           f"{data['scene']['n_views']}, "
           f"{data['contamination']:.0%} of readings wrong.")
    ax.set_xlim(-0.06, 1.0)
    ax.set_ylim(0.05, 0.60)
    _legend(ax, loc="lower right")

    ax.annotate(
        "coverage and the oracle both\nbunch the photos in one place",
        xy=(0.019, 0.20), xytext=(0.20, 0.16), color=INK_SOFT, fontsize=9,
        ha="left", va="center",
        arrowprops=dict(arrowstyle="-", color=INK_SOFT, linewidth=1.0,
                        connectionstyle="arc3,rad=-0.2"))

    out = os.path.join(FIGURES, "fig2_spread_vs_accuracy.png")
    fig.tight_layout()
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    print(f"  wrote {out}")


# ===========================================================================
# Figure 3 -- why the first hypothesis failed
# ===========================================================================

def fig3_ordered_vs_unordered():
    """Plotted as the GAIN over using every photo, because that is the whole
    question. Above the zero line means a budget beat using everything."""
    with open(os.path.join(RESULTS,
                           "exp1b_ordered_vs_unordered.json")) as f:
        data = json.load(f)
    budgets = np.array(data["budgets"])

    panels = [("n96|realistic|bias1", "Wrong readings are biased"),
              ("n96|realistic|bias0", "Wrong readings are random noise")]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.8), dpi=200, sharey=True)
    for ax, (key, panel_title) in zip(axes, panels):
        block = data["conditions"][key]
        ax.axhline(0, color=INK_SOFT, linewidth=1.3, zorder=2)

        for rule in ("oracle", "most_spread", "random"):
            colour, marker, label = RULE_STYLE[rule]
            r = block["rules"][rule]
            mu = np.array(r["mean_curve"])
            se = np.array(r["sem_curve"])
            gain = mu - mu[-1]
            kind = "ordered" if rule == "oracle" else "unordered"
            ax.fill_between(budgets, gain - se, gain + se, color=colour,
                            alpha=0.18, linewidth=0, zorder=3)
            ax.plot(budgets, gain, color=colour, linewidth=2.0, marker=marker,
                    markersize=5.0, markeredgecolor="white",
                    markeredgewidth=0.9, zorder=4,
                    label=f"{label}  [{kind}]")

        peak = block["rules"]["oracle"]
        if peak["peak"]:
            ax.scatter([peak["best_budget"]], [peak["gain"]], s=300,
                       facecolor="none", edgecolor=ORANGE, linewidth=2.0,
                       zorder=6)
            ax.annotate(f"crosses zero\n{peak['gain']:+.3f}, z = {peak['z']:.1f}",
                        (peak["best_budget"], peak["gain"]),
                        xytext=(-16, 40), textcoords="offset points",
                        color=INK, fontsize=9.5, fontweight="bold",
                        ha="center",
                        arrowprops=dict(arrowstyle="-", color=INK_SOFT,
                                        linewidth=1.0))
        else:
            ax.text(0.97, 0.12, "nothing crosses zero",
                    transform=ax.transAxes, color=INK_SOFT, fontsize=10,
                    ha="right", fontstyle="italic")

        _style(ax, "Number of photos labelled",
               "Accuracy minus accuracy using all 120 photos"
               if ax is axes[0] else "",
               panel_title)
        ax.set_xlim(0, budgets[-1] + 4)

    axes[0].set_ylim(-0.22, 0.055)
    _legend(axes[0], loc="lower right")

    fig.suptitle("A budget peak needs ordered selection AND biased errors",
                 color=INK, fontsize=13, fontweight="bold", x=0.008,
                 ha="left", y=0.995)
    fig.text(0.008, 0.922,
             "96 objects, 24 independent scenes, bands are one standard error. "
             "Above the line means a smaller budget beat using every photo.",
             color=INK_SOFT, fontsize=9.5, ha="left")

    out = os.path.join(FIGURES, "fig3_ordered_vs_unordered.png")
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    print(f"  wrote {out}")


def fig4_real_camera_paths():
    """How spread out each rule's chosen photos are, on real camera paths."""
    with open(os.path.join(RESULTS, "exp6_real_camera_paths.json")) as f:
        data = json.load(f)

    order = ["most_spread", "evenly_spaced", "random", "most_coverage"]
    labels = {"fox": "fox\nhandheld orbit",
              "tum_desk": "tum_desk\nindoor orbit",
              "kitti00": "kitti00\ncar driving",
              "tum_xyz": "tum_xyz\nbarely moves"}
    scenes = [s for s in ("fox", "tum_desk", "kitti00", "tum_xyz")
              if s in data["scenes"] and data["scenes"][s]["capture"]]

    fig, ax = plt.subplots(figsize=(10.4, 5.8), dpi=200)
    group_w, bar_w = 0.80, 0.80 / len(order)

    for bi, rule in enumerate(order):
        colour, _, label = RULE_STYLE[rule]
        xs, ys, es = [], [], []
        for gi, s in enumerate(scenes):
            r = data["scenes"][s]["capture"]["rules"][rule]
            xs.append(gi - group_w / 2 + bar_w * (bi + 0.5))
            ys.append(r["spread_mean"])
            es.append(r["spread_sem"])
        ax.bar(xs, ys, width=bar_w * 0.88, color=colour, label=label,
               zorder=3, linewidth=0)
        ax.errorbar(xs, ys, yerr=es, fmt="none", ecolor=INK_SOFT,
                    elinewidth=1.1, capsize=3, zorder=4)

    # Mark the captures where no rule had room to differ.
    for gi, s in enumerate(scenes):
        c = data["scenes"][s]["capture"]
        if c["degenerate"]:
            ax.text(gi, 0.035, "no directional\nfreedom to use",
                    color=INK_SOFT, fontsize=9, ha="center", va="bottom",
                    fontstyle="italic")

    ax.set_xticks(range(len(scenes)))
    ax.set_xticklabels([labels.get(s, s) for s in scenes], color=INK,
                       fontsize=10)
    _style(ax, "", "Spread of the chosen photos' viewing directions",
           "On real camera paths, picking by direction beats both rules "
           "people actually use",
           "Ours beats every-Nth and coverage on all four. Random is a strong "
           "baseline and edges us out on fox, the smallest capture.")
    ax.tick_params(axis="x", labelsize=10)
    ax.set_ylim(0, 1.0)
    ax.set_xlim(-0.62, len(scenes) - 0.38)
    ax.text(1.0, -0.14, "120 frames per capture, 5 labelled, 24 target "
            "layouts, bars are one standard error.",
            transform=ax.transAxes, color=INK_SOFT, fontsize=9, ha="right")
    _legend(ax, loc="upper left", ncol=2)

    out = os.path.join(FIGURES, "fig4_real_camera_paths.png")
    fig.tight_layout()
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    print(f"  wrote {out}")


def main():
    os.makedirs(FIGURES, exist_ok=True)
    missing = [f for f in ("exp1_budget_sweep.json",
                           "exp2_selector_comparison.json",
                           "exp1b_ordered_vs_unordered.json")
               if not os.path.exists(os.path.join(RESULTS, f))]
    if missing:
        print("Run the experiments first. Missing:",
              ", ".join(missing))
        return 1
    print("making figures from saved results")
    fig1_no_peak()
    fig2_spread_vs_accuracy()
    fig3_ordered_vs_unordered()
    if os.path.exists(os.path.join(RESULTS, "exp6_real_camera_paths.json")):
        fig4_real_camera_paths()
    else:
        print("  (skipping fig4, run exp6 first)")
    print("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
