# -*- coding: utf-8 -*-
"""Three complementary benchmark views of the wind-field imputation task.

Generates three standalone figures from the same benchmark CSVs:

  1. fig_line_mae_rate.png/pdf   — line chart: MAE vs occlusion rate
                                    (10/30/50%) per method (completion +
                                    downstream prediction), Ours highlighted.
  2. fig_radar_metrics.png/pdf   — radar chart: normalized 6-metric profile
                                    (MAE/RMSE/MAPE/R2/W-HFF/CC) at 50%
                                    occlusion, Ours vs key baselines.
  3. fig_heatmap_metrics.png/pdf — heatmap: methods x metrics leaderboard
                                    at 50% occlusion, per-column normalized
                                    goodness + raw-value annotations.

The trivial "Zero-fill" baseline is excluded from all three (its MAE ~3.2
flattens every scale); it stays in the source tables.
"""
import os
import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "figures")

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

COMP_ORDER = [
    "linear", "knn", "brits", "saits", "hess", "biconvlstm",
    "cgan", "dsaunet", "gain", "Ours (补全固定)", "Ours (联合训练)",
]
PRED_ORDER = [
    "linear", "gain", "saits", "hess", "biconvlstm",
    "CGAN (U-Net++, TGRS'23)", "DSA-UNet (RS'23)",
    "Ours (补全固定)", "Ours (联合训练)",
]

METRICS = ["MAE", "RMSE", "MAPE(%)", "R2", "W-HFF", "CC"]
LOWER_BETTER = {"MAE", "RMSE", "MAPE(%)", "W-HFF"}

C_BASE = "#AEB9C6"
C_FIXED = "#C98A1B"
C_JOINT = "#B4281E"

GRAY_RAMP = ["#8B9AA8", "#A5B1BD", "#C0CAD4"]


def read_csv(path):
    """Return {method: {metric: value|nan}}."""
    out = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            method = r["补全方法"].strip()
            d = {}
            for key in METRICS:
                raw = r.get(key, "").strip()
                d[key] = float(raw) if raw not in ("", "nan") else np.nan
            out[method] = d
    return out


def label_of(raw):
    return RAW2LABEL.get(raw, (raw, "baseline"))


def _spines(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#999999")
        ax.spines[s].set_linewidth(0.7)


def fig_line():
    comp = {r: read_csv(p) for r, p in COMP_FILES.items()}
    pred = {r: read_csv(p) for r, p in PRED_FILES.items()}
    rates = [0.10, 0.30, 0.50]
    x = [10, 30, 50]

    fig, axes = plt.subplots(1, 2, figsize=(8.0, 4.2))

    def draw(ax, files, order, title):
        for raw in order:
            label, cat = label_of(raw)
            ys = [files[r].get(raw, {}).get("MAE", np.nan) for r in rates]
            ys = [y if np.isfinite(y) else np.nan for y in ys]
            if cat == "ours_joint":
                ax.plot(x, ys, color=C_JOINT, lw=2.6, marker="o", ms=5,
                        label=label, zorder=5)
            elif cat == "ours_fixed":
                ax.plot(x, ys, color=C_FIXED, lw=1.8, marker="s", ms=4,
                        ls="--", label=label, zorder=4)
            else:
                ax.plot(x, ys, color=C_BASE, lw=1.0, alpha=0.55, zorder=2)
        ax.set_xticks(x)
        ax.set_xticklabels(["10%", "30%", "50%"], fontsize=9)
        ax.set_xlabel("Occlusion rate", fontsize=9)
        ax.set_ylabel("MAE", fontsize=9)
        ax.set_title(title, fontsize=10, loc="left", fontweight="bold", pad=8)
        ax.grid(axis="y", ls="--", lw=0.5, color="#E3E3E3", zorder=0)
        ax.set_axisbelow(True)
        _spines(ax)

    draw(axes[0], comp, COMP_ORDER, "(a)  Completion (imputation)")
    draw(axes[1], pred, PRED_ORDER, "(b)  Downstream prediction")

    handles = [
        plt.Line2D([], [], color=C_JOINT, lw=2.6, marker="o", ms=5, label="Ours (joint)"),
        plt.Line2D([], [], color=C_FIXED, lw=1.8, marker="s", ms=4, ls="--", label="Ours (fixed)"),
        plt.Line2D([], [], color=C_BASE, lw=1.0, label="Baselines"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               fontsize=8.5, bbox_to_anchor=(0.5, -0.03))

    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(os.path.join(OUT, "fig_line_mae_rate.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(OUT, "fig_line_mae_rate.pdf"), bbox_inches="tight")
    plt.close(fig)
    print("saved: fig_line_mae_rate")


def fig_radar():
    comp50 = read_csv(COMP_FILES[0.50])
    methods = [m for m in COMP_ORDER if m != "zero"]

    norm = {}
    for m in METRICS:
        vals = [comp50[mm][m] for mm in methods if np.isfinite(comp50[mm][m])]
        lo, hi = min(vals), max(vals)
        span = hi - lo
        for mm in methods:
            v = comp50[mm][m]
            norm.setdefault(mm, {})
            if not np.isfinite(v):
                norm[mm][m] = np.nan
            elif span < 1e-12:
                norm[mm][m] = 1.0
            elif m in LOWER_BETTER:
                norm[mm][m] = (hi - v) / span
            else:
                norm[mm][m] = (v - lo) / span

    selected = [
        ("Ours (联合训练)", C_JOINT, 2.4, 0.22),
        ("Ours (补全固定)", C_FIXED, 1.6, 0.10),
        ("gain", GRAY_RAMP[0], 1.4, 0.06),
        ("saits", GRAY_RAMP[1], 1.4, 0.06),
        ("biconvlstm", GRAY_RAMP[2], 1.4, 0.06),
    ]

    labels = ["MAE", "RMSE", "MAPE", r"R$^2$", "W-HFF", "CC"]
    angles = np.linspace(0, 2 * np.pi, len(METRICS), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(4.6, 4.6), subplot_kw=dict(polar=True))

    for raw, color, lw, alpha in selected:
        vals = [norm[raw][m] for m in METRICS]
        vals += vals[:1]
        ax.plot(angles, vals, color=color, lw=lw, zorder=4)
        ax.fill(angles, vals, color=color, alpha=alpha, zorder=2)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.5", "0.75", "1.0"], fontsize=7, color="#999999")
    ax.grid(color="#DDDDDD", lw=0.6)
    ax.set_title("Completion @ 50% occlusion (normalized, 1 = best)",
                 fontsize=9.5, pad=18, loc="center")

    handles = [
        plt.Line2D([], [], color=C_JOINT, lw=2.4, label="Ours (joint)"),
        plt.Line2D([], [], color=C_FIXED, lw=1.6, label="Ours (fixed)"),
        plt.Line2D([], [], color=GRAY_RAMP[0], lw=1.4, label="GAIN"),
        plt.Line2D([], [], color=GRAY_RAMP[1], lw=1.4, label="SAITS"),
        plt.Line2D([], [], color=GRAY_RAMP[2], lw=1.4, label="BiConvLSTM"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False,
               fontsize=8, bbox_to_anchor=(0.5, -0.04))

    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(os.path.join(OUT, "fig_radar_metrics.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(OUT, "fig_radar_metrics.pdf"), bbox_inches="tight")
    plt.close(fig)
    print("saved: fig_radar_metrics")


def fig_heatmap():
    comp50 = read_csv(COMP_FILES[0.50])
    methods = [m for m in COMP_ORDER if m != "zero"]
    methods.sort(key=lambda m: comp50[m]["MAE"])

    norm = np.zeros((len(methods), len(METRICS)))
    for j, m in enumerate(METRICS):
        col = [comp50[mm][m] for mm in methods]
        lo, hi = min(col), max(col)
        span = hi - lo
        for i in range(len(methods)):
            v = comp50[methods[i]][m]
            if span < 1e-12:
                norm[i, j] = 1.0
            elif m in LOWER_BETTER:
                norm[i, j] = (hi - v) / span
            else:
                norm[i, j] = (v - lo) / span

    ylabels = [label_of(m)[0] for m in methods]
    col_labels = ["MAE", "RMSE", "MAPE", r"R$^2$", "W-HFF", "CC"]
    fmt = {"MAE": "{:.2f}", "RMSE": "{:.2f}", "MAPE(%)": "{:.1f}",
           "R2": "{:.3f}", "W-HFF": "{:.3f}", "CC": "{:.3f}"}

    fig, ax = plt.subplots(figsize=(5.4, 5.0))
    cmap = plt.get_cmap("YlGnBu").copy()
    cmap.set_bad("#F0F0F0")

    im = ax.imshow(norm, cmap=cmap, aspect="auto", vmin=0, vmax=1)

    ax.set_xticks(np.arange(len(METRICS)))
    ax.set_xticklabels(col_labels, fontsize=9)
    ax.set_yticks(np.arange(len(methods)))
    ax.set_yticklabels(ylabels, fontsize=8.5)
    for tick, raw in zip(ax.get_yticklabels(), methods):
        _, cat = label_of(raw)
        if cat == "ours_joint":
            tick.set_color(C_JOINT)
            tick.set_fontweight("bold")

    for i in range(len(methods)):
        for j in range(len(METRICS)):
            raw_val = comp50[methods[i]][METRICS[j]]
            txt = fmt[METRICS[j]].format(raw_val)
            color = "white" if norm[i, j] > 0.55 else "#333333"
            ax.text(j, i, txt, ha="center", va="center", fontsize=7.5, color=color)

    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(top=False, bottom=False, left=False, right=False, length=0)
    ax.set_xlabel("Metric", fontsize=9)
    ax.set_title("Completion @ 50% occlusion  (rows sorted by MAE, dark = better)",
                 fontsize=9.5, loc="left", pad=8)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.ax.tick_params(labelsize=7)
    cbar.set_label("normalized (1 = best)", fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_heatmap_metrics.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(OUT, "fig_heatmap_metrics.pdf"), bbox_inches="tight")
    plt.close(fig)
    print("saved: fig_heatmap_metrics")


def main():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 9,
        "axes.linewidth": 0.7,
        "axes.edgecolor": "#999999",
    })
    os.makedirs(OUT, exist_ok=True)
    fig_line()
    fig_radar()
    fig_heatmap()


if __name__ == "__main__":
    main()