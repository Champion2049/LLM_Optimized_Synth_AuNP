"""Data figures of the paper, drawn from the result files the analysis scripts write.

  fig_turkevich_sizes.pdf  sizes of the same Turkevich papers by the mining rule and by verified extraction
  fig_model_vs_route.pdf   route median against the three models, cross-validated and on later papers
  fig_learning_curve.pdf   skill against the number of papers
  fig_suggestions.pdf      how often a suggested route or protocol hits a target size in unseen papers

Usage: python experiments/llm_extraction/make_paper_figures.py [output folder, default paper]
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

OUT = sys.argv[1] if len(sys.argv) > 1 else "paper"
HERE = os.path.dirname(os.path.abspath(__file__))
INK, SOFT, GRID = "#1f1f1f", "#5f5f5f", "#e3e3e3"
GRAY, BLUE, ORANGE, AQUA = "#8f8f8f", "#257de0", "#f47230", "#00b894"
W = 5.2  # text width, inches
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7.5,
                     "axes.edgecolor": SOFT, "axes.linewidth": 0.6, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": SOFT, "ytick.color": SOFT, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "legend.frameon": False})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def turkevich_sizes():
    g = pd.read_csv(os.path.join(HERE, "noise_comparison_pairs.csv"))
    panels = [("Turkevich", "corpus_nm", "Turkevich papers in both datasets"),
              ("standard Turkevich protocol", "rule_nm", "Standard Turkevich protocol")]
    bins = np.geomspace(1, 300, 31)
    fig, axes = plt.subplots(2, 2, figsize=(W, 2.6), sharex=True, sharey="col")
    for c, (subset, mined, title) in enumerate(panels):
        d = g[g.subset.eq(subset) & g[mined].between(1, 300) & g.verified_nm.notna()]
        for r, (col, name, color) in enumerate(((mined, "Mined", ORANGE), ("verified_nm", "Verified", BLUE))):
            ax, x = axes[r, c], d[col]
            ax.hist(x, bins=bins, color=color, edgecolor="white", linewidth=0.8)
            ax.set_xscale("log")
            ax.yaxis.grid(True, color=GRID, linewidth=0.6)
            ax.set_axisbelow(True)
            ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3, integer=True))
            ax.text(0.03, 0.95, f"{name}\nlog SD {np.log(x).std(ddof=0):.2f}", transform=ax.transAxes, va="top", linespacing=1.4,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
            ax.set_xticks([1, 3, 10, 30, 100, 300], ["1", "3", "10", "30", "100", "300"])
            ax.minorticks_off()
        axes[0, c].set_title(f"{'ab'[c]}   {title} (n = {len(d)})", fontsize=7.5, loc="left", fontweight="bold")
        axes[1, c].set_xlabel("Reported diameter (nm, log scale)")
    fig.supylabel("Papers", fontsize=7.5, x=0.02)
    fig.tight_layout(h_pad=0.6, w_pad=1.2)
    save(fig, "fig_turkevich_sizes.pdf")


def model_vs_route():
    cur, mined = json.load(open("exp_curated_model_results.json")), json.load(open("exp_real_model_results.json"))
    dr, two = cur["defined_routes"], cur["with_second_tier"]
    sets = [("Mined", mined["n_papers"], mined["cross_validation_5x5"], mined["time_split_median_year"]),
            ("Verified,\nboth tiers", two["n_recipes"], two["grouped_cv_5x5"], two["time_split_median_year"]),
            ("Verified,\nmain tier", cur["n_recipes"], cur["grouped_cv_5x5"], cur["time_split_median_year"]),
            ("Verified,\ndefined routes", dr["n_recipes"], dr["grouped_cv_5x5"], dr["time_split_median_year"])]
    series = [("route median", "Route median", GRAY), ("Ridge", "Ridge", BLUE), ("Random forest", "Random forest", ORANGE),
              ("XGBoost", "XGBoost", AQUA)]
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.35), sharey=True)
    w = 0.2
    for ax, which, title in ((axes[0], 2, "a   Papers held out (5 x 5 cross-validation)"), (axes[1], 3, "b   Later papers held out (time split)")):
        for i, (key, name, color) in enumerate(series):
            y = [s[which][key]["r2_log"] for s in sets]
            x = np.arange(len(sets)) + (i - 1.5) * w
            sd = [s[2][key].get("r2_log_sd", 0) for s in sets] if which == 2 else None
            ax.bar(x, y, width=w - 0.025, color=color, label=name, yerr=sd, error_kw={"elinewidth": 0.7, "ecolor": INK})
        ax.set_xticks(range(len(sets)), [f"{s[0]}\n(n = {s[1]:,})" for s in sets], fontsize=6.3)
        ax.tick_params(axis="x", length=0)
        ax.yaxis.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.set_title(title, fontsize=7.2, loc="left", fontweight="bold")
    axes[0].set_ylabel("$R^2$ on log size")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.53, 1.07), columnspacing=1.6, handlelength=1.1)
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig_model_vs_route.pdf")


def learning_curve():
    cur = json.load(open("exp_curated_model_results.json"))
    curves = [("Defined routes", cur["defined_routes"]["learning_curve"], BLUE), ("All routes", cur["learning_curve"], ORANGE)]
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.3))
    for ax, key, title, lab in ((axes[0], "XGBoost", "a   Overall skill", "$R^2$ on log size"),
                                (axes[1], "within_XGBoost", "b   Skill within a route", "Within-route $R^2$")):
        for name, lc, color in curves:
            # the smallest subsets (about 50 papers) scatter too widely to read
            pts = [v for f, v in lc.items() if float(f) >= 0.25]
            x, y, s = (np.array([p[k] for p in pts]) for k in ("papers", key, key + "_sd"))
            ax.fill_between(x, y - s, y + s, color=color, alpha=0.12, linewidth=0)
            ax.plot(x, y, color=color, linewidth=1.5, marker="o", markersize=4.5, markeredgecolor="white", markeredgewidth=0.8, label=name)
            if key == "XGBoost":
                ax.plot(x, [p["route median"] for p in pts], color=color, linewidth=1, linestyle=(0, (4, 2.5)))
        ax.yaxis.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.set_xlim(60, 480)
        ax.set_xlabel("Papers available")
        ax.set_ylabel(lab)
        ax.set_title(title, fontsize=7.5, loc="left", fontweight="bold")
    axes[1].axhline(0, color=SOFT, linewidth=0.9, linestyle=(0, (4, 2.5)))
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=BLUE, marker="o", markersize=4.5, linewidth=1.5), Line2D([], [], color=ORANGE, marker="o", markersize=4.5, linewidth=1.5),
         Line2D([], [], color=SOFT, linewidth=1, linestyle=(0, (4, 2.5)))]
    fig.legend(h, ["XGBoost, defined routes", "XGBoost, all routes", "Route median (same colours)"], loc="upper center", ncol=3,
               bbox_to_anchor=(0.53, 1.08), columnspacing=1.6)
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig_learning_curve.pdf")


def suggestions():
    res = json.load(open("exp_suggestions.json"))["screen"]
    series = [("random", "Protocol at random", GRAY), ("route", "Suggested route", BLUE), ("forest", "Suggested protocols (forest)", ORANGE)]
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.0), sharey=True)
    for c, (key, title) in enumerate((("cross_validated", "Papers held out"), ("later_papers", "Later papers"))):
        ax, d = axes[c], res[key]["by_target"]
        x = np.arange(len(d))
        for i, (k, label, color) in enumerate(series):
            ax.bar(x + (i - 1) * 0.27, [100 * v[k] for v in d.values()], 0.25, color=color, label=label)
        ax.set_xticks(x, list(d))
        ax.tick_params(axis="x", length=0)
        ax.yaxis.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.set_xlabel("Target diameter (nm)")
        ax.set_title(f"{'ab'[c]}   {title}", fontsize=7.5, loc="left", fontweight="bold")
    axes[0].set_ylabel("Size within 1.25x of target (%)")
    fig.tight_layout(w_pad=1.0, rect=(0, 0, 1, 0.92))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, columnspacing=1.6, handlelength=1.2)
    save(fig, "fig_suggestions.pdf")


if __name__ == "__main__":
    turkevich_sizes()
    model_vs_route()
    learning_curve()
    suggestions()
    print("figures written to", OUT)
