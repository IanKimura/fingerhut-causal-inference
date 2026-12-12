"""Render the report PDFs from saved E-016 and E-017 aggregate diagnostics."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

LABELS = {
    "shopping_recency": "Shopping recency",
    "shopping_frequency": "Shopping frequency",
    "purchase_count": "Previous purchase count",
    "catalog_count": "Historical catalog count",
    "promotion_count": "Historical promotion count",
    "observed_tenure": "Observed customer tenure",
    "catalog_count = 0": "Zero historical catalogs",
    "promotion_count = 0": "Zero historical promotions",
}
BLUE, RUST = "#00638a", "#a84219"
PERCENTILES = [0, 1, 5, 25, 50, 75, 95, 99, 99.9, 100]


def love_plot(plt, m0, m1):
    baseline = {row[0]: row for row in m0["balance"]}
    refined = {row[0]: row for row in m1["balance"]}
    assert all(baseline[name][-2] == refined[name][-2] for name in LABELS)
    fig, ax = plt.subplots(figsize=(7.1, 4.15), facecolor="white")
    fig.subplots_adjust(left=.345, right=.98, bottom=.15, top=.84)
    y = np.array([0, 1, 2, 3, 4, 5, 6.22, 7.22])
    for title, rows, column, marker, color, offset in [
        ("Unweighted", baseline, -2, "o", "#575757", -.21),
        ("M0", baseline, -1, "s", BLUE, 0),
        ("M1", refined, -1, "D", RUST, .21),
    ]:
        ax.scatter([abs(rows[name][column]) for name in LABELS], y+offset,
                   marker=marker, s=34, facecolors="white" if title == "Unweighted" else color,
                   edgecolors=color, linewidths=1.15, label=title, zorder=4)
    ax.axvline(.1, color="#505050", linestyle=(0,(4,3)), linewidth=1.05, label="0.10 reference")
    ax.axhline(5.61, color="#dedede", linewidth=.75, zorder=1)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e9e9e9", linewidth=.65)
    ax.set_yticks(y, list(LABELS.values()))
    ax.set(ylim=(7.68,-.48), xlim=(-.023,1.385))
    ticks = np.arange(0,1.21,.2)
    ax.set_xticks(ticks, [f"{v:.1f}" for v in ticks])
    ax.set_xlabel("Absolute standardized mean difference", labelpad=8)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set(color="#b6b6b6", linewidth=.75)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.tick_params(axis="x", length=3, width=.65, color="#929292")
    ax.legend(loc="upper left", bbox_to_anchor=(-.018,1.17), ncol=4, frameon=False,
              columnspacing=1.45, handletextpad=.45)
    return fig


def overlap_plot(plt, m1):
    from matplotlib.ticker import PercentFormatter

    fig, ax = plt.subplots(figsize=(7.1, 4.15), facecolor="white")
    fig.subplots_adjust(left=.123, right=.966, bottom=.16, top=.84)
    treated, untreated = m1["overlap"]
    assert (treated[0], treated[1], untreated[0], untreated[1]) == (True, 167029, False, 432137)
    for row, label, marker, color, style in [
        (treated, "Treated (both exposures)", "s", BLUE, "-"),
        (untreated, "Untreated (neither exposure)", "D", RUST, (0,(5,2.5))),
    ]:
        ax.plot(row[2:-4], PERCENTILES, color=color, label=label, marker=marker,
                markersize=3.8, linewidth=1.55, linestyle=style, clip_on=False)
    ax.set(xlim=(0,1), ylim=(0,100), xlabel="Estimated probability of joint exposure (M1)",
           ylabel="Within-group percentile")
    ticks = np.linspace(0, 1, 6)
    ax.set_xticks(ticks, [f"{v:.1f}" for v in ticks])
    ax.set_yticks(np.arange(0,101,20))
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    ax.set_axisbelow(True)
    ax.grid(color="#e9e9e9", linewidth=.65)
    for side in ("top","right"):
        ax.spines[side].set_visible(False)
    for side in ("bottom","left"):
        ax.spines[side].set(color="#b6b6b6", linewidth=.75)
    ax.tick_params(length=3, width=.65, color="#929292")
    ax.legend(loc="upper left", bbox_to_anchor=(-.014,1.17), ncol=2, frameon=False,
              columnspacing=1.8, handletextpad=.55)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--joint-m0", type=Path, required=True)
    parser.add_argument("--joint-m1", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    args = parser.parse_args()
    m0, m1 = [json.loads(path.read_text()) for path in (args.joint_m0,args.joint_m1)]
    args.output_directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="fingerhut-mpl-") as cache:
        os.environ.setdefault("MPLCONFIGDIR", cache)
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans",
                             "font.size": 9, "axes.labelsize": 10})
        for name, fig in [("covariate_balance", love_plot(plt,m0,m1)),
                          ("propensity_overlap", overlap_plot(plt,m1))]:
            with (args.output_directory / f"{name}.pdf").open("xb") as handle:
                fig.savefig(handle, format="pdf", facecolor="white")
            plt.close(fig)


if __name__ == "__main__":
    main()
