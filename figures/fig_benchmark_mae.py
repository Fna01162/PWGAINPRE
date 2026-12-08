# -*- coding: utf-8 -*-
"""Wind-field imputation + downstream prediction benchmark figure (polished).

Reads the paper's benchmark tables:
  - Completion  (表4-X): compare/outputs/table4X_completion_test_{10,50}.csv
                         + compare/table4X_completion_test_30.csv
  - Downstream  (表4-Y): compare/outputs/table4Y_downstream_test_{10,50}.csv
                         + compare/table4Y_downstream_test_30.csv

Produces a two-panel horizontal grouped-bar chart of MAE across three
occlusion rates (10% / 30% / 50%). The trivial "Zero-fill" baseline is
excluded (its MAE ~3.2 dominates the axis and flattens all other bars);
it remains in the source tables.

Output: figures/fig_benchmark_mae.png (300 dpi) + .pdf (vector).
"""
import os
import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ----------------------------------------------------------------------
# data sources (occlusion rate -> csv path)
# ----------------------------------------------------------------------
COMP_FILES = {
    0.10: os.path.join(BASE, "compare", "outputs", "table4X_completion_test_10.csv"),
    0.30: os.path.join(BASE, "compare", "table4X_completion_test_30.csv"),
    0.50: os.path.join(BASE, "compare", "outputs", "table4X_completion_test_50.csv"),
}
PRED_FILES = {
    0.10: os.path.join(BASE, "compare", "outputs", "table4Y_downstream_test_10.csv"),
    0.30: os.path.join(BASE, "compare", "table4Y_downstream_test_30.csv"),
    0.50: os.path.join(BASE, "compare", "outputs", "table4Y_downstream_test_50.csv"),
}

# raw method name -> (short label, category)
RAW2LABEL = {
    "linear": ("Linear", "baseline"),
    "knn": ("KNN", "baseline"),
    "brits": ("BRITS", "baseline"),
    "saits": ("SAITS", "baseline"),
    "hess": ("HESS", "baseline"),
    "biconvlstm": ("BiConvLSTM", "baseline"),
    "cgan": ("CGAN", "baseline"),
    "CGAN (U-Net++, TGRS'23)": ("CGAN", "baseline"),
    "dsaunet": ("DSA-UNet", "baseline"),
    "DSA-UNet (RS'23)": ("DSA-UNet", "baseline"),
    "gain": ("GAIN", "baseline"),
    "Ours (补全固定)": ("Ours-fixed", "ours_fixed"),
    "Ours (联合训练)": ("Ours (joint)", "ours_joint"),
}

# display order (top -> bottom); "zero" excluded (trivial, axis-flattening)
COMP_ORDER = [
    "linear", "knn", "brits", "saits", "hess", "biconvlstm",
    "cgan", "dsaunet", "gain", "Ours (补全固定)", "Ours (联合训练)",
]
PRED_ORDER = [
    "linear", "gain", "saits", "hess", "biconvlstm",
    "CGAN (U-Net++, TGRS'23)", "DSA-UNet (RS'23)",
    "Ours (补全固定)", "Ours (联合训练)",
]

RATES = [0.10, 0.30, 0.50]

# three shades per category (light -> dark = 10% -> 50%)
COLORS = {
    "baseline": ["#C7D6E8", "#8FAECB", "#5B7FA6"],
    "ours_fixed": ["#F3D9A3", "#E6B14A", "#C98A1B"],
    "ours_joint": ["#F2B4AE", "#E0594F", "#B4281E"],
}

# representative swatch used in the legend (mid shade)
LEGEND_SWATCH = {"baseline": "#8FAECB", "ours_fixed": "#E6B14A", "ours_joint": "#E0594F"}


def read_mae(path):
    """Return {raw_method: MAE} from a benchmark CSV (utf-8-sig)."""
    out = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            method = row["补全方法"].strip()
            out[method] = float(row["MAE"])
    return out


def collect(files, order):
    """Return (labels, categories, matrix[N_methods, 3]) with NaN for missing."""
    labels, cats, matrix = [], [], []
    for raw in order:
        label, cat = RAW2LABEL[raw]
        labels.append(label)
        cats.append(cat)
        matrix.append([files[r].get(raw, np.nan) for r in RATES])
    return labels, cats, np.array(matrix, dtype=float)


def draw_panel(ax, labels, cats, matrix, title):
    n = len(labels)
    y = np.arange(n)
    bar_h = 0.22
    gap = 0.02

    for i in range(n):
        cat = cats[i]
        for j in range(len(RATES)):
            val = matrix[i, j]
            if not np.isfinite(val):
                continue
            off = (j - 1) * (bar_h + gap)
            is_ours = cat in ("ours_joint", "ours_fixed")
            color = COLORS[cat][j]
            ax.barh(y[i] + off, val, height=bar_h, color=color,
                    edgecolor="#FFFFFF" if is_ours else "none",
                    linewidth=0.8 if is_ours else 0.0,
                    zorder=3)

            if is_ours:
                ax.text(val + 0.02, y[i] + off, f"{val:.2f}",
                        va="center", ha="left", fontsize=7.5,
                        color="#333333", fontweight="bold", zorder=4)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5)
    for tick, cat in zip(ax.get_yticklabels(), cats):
        if cat == "ours_joint":
            tick.set_color("#B4281E")
            tick.set_fontweight("bold")
        elif cat == "ours_fixed":
            tick.set_color("#A97B10")

    ax.invert_yaxis()
    ax.set_xlim(0, None)
    ax.set_xlabel("MAE", fontsize=9, labelpad=4)
    ax.set_title(title, fontsize=10, loc="left", fontweight="bold", pad=8)
    ax.tick_params(axis="x", labelsize=8)
    ax.grid(axis="x", ls="--", lw=0.5, color="#E3E3E3", zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#999999")
        ax.spines[s].set_linewidth(0.7)


def main():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 9,
        "axes.linewidth": 0.7,
        "axes.edgecolor": "#999999",
    })

    comp = {r: read_mae(p) for r, p in COMP_FILES.items()}
    pred = {r: read_mae(p) for r, p in PRED_FILES.items()}

    comp_labels, comp_cats, comp_mat = collect(comp, COMP_ORDER)
    pred_labels, pred_cats, pred_mat = collect(pred, PRED_ORDER)

    fig, axes = plt.subplots(1, 2, figsize=(8.0, 4.6))
    draw_panel(axes[0], comp_labels, comp_cats, comp_mat, "(a)  Completion (imputation)")
    draw_panel(axes[1], pred_labels, pred_cats, pred_mat, "(b)  Downstream prediction")

    # unified legend: occlusion-rate shades + Ours colors
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=COLORS["baseline"][0]),
        plt.Rectangle((0, 0), 1, 1, color=COLORS["baseline"][1]),
        plt.Rectangle((0, 0), 1, 1, color=COLORS["baseline"][2]),
        plt.Rectangle((0, 0), 1, 1, color=LEGEND_SWATCH["ours_fixed"]),
        plt.Rectangle((0, 0), 1, 1, color=LEGEND_SWATCH["ours_joint"]),
    ]
    labels = ["10%", "30%", "50%", "Ours (fixed)", "Ours (joint)"]
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False,
               fontsize=8.5, handlelength=1.2, handleheight=0.9,
               columnspacing=1.4, bbox_to_anchor=(0.5, -0.02),
               title="Occlusion rate", title_fontsize=8.5)

    fig.tight_layout(rect=[0, 0.03, 1, 1])

    out_dir = os.path.join(BASE, "figures")
    os.makedirs(out_dir, exist_ok=True)
    png = os.path.join(out_dir, "fig_benchmark_mae.png")
    pdf = os.path.join(out_dir, "fig_benchmark_mae.pdf")
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    print("saved:", png)
    print("saved:", pdf)


if __name__ == "__main__":
    main()