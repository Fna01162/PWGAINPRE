# -*- coding: utf-8 -*-
"""指标 vs 缺失率 曲线（真实数据版）。

数据源：compare/outputs/table4_rates_summary.csv，里面有两段表
（补全表 4-X / 预测表 4-Y），各自是 10 个基线 + Ours 在 10/30/50% 缺失率下的
MAE / RMSE / MAPE / R2 / W-HFF / CC。脚本只读这个 CSV，不再写死任何数字。

用法：
  python vis/code_artifact.py
  python vis/code_artifact.py --task prediction
  python vis/code_artifact.py --methods linear,hess,dsaunet,gain
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(ROOT, "compare", "outputs", "table4_rates_summary.csv")
OUT_DIR = os.path.join(ROOT, "vis", "out")

RATES = [10, 30, 50]

LABELS = {
    "zero": "Zero-filling",
    "linear": "Linear interp",
    "knn": "KNN",
    "brits": "BRITS",
    "saits": "SAITS",
    "hess": "HESS",
    "biconvlstm": "Bi-ConvLSTM",
    "cgan": "CGAN (U-Net++)",
    "CGAN (U-Net++, TGRS'23)": "CGAN (U-Net++)",
    "dsaunet": "DSA-UNet",
    "DSA-UNet (RS'23)": "DSA-UNet",
    "gain": "GAIN",
    "Ours (联合训练)": "PWGAIN-PRE (Ours)",
}

PALETTE = {
    "zero": "#9E9E9E",
    "linear": "#8C564B",
    "knn": "#BCBD22",
    "brits": "#7F7F7F",
    "saits": "#C5B0D5",
    "hess": "#17BECF",
    "biconvlstm": "#FF7F0E",
    "cgan": "#9467BD",
    "dsaunet": "#1F77B4",
    "gain": "#2CA02C",
    "Ours (联合训练)": "#D62728",
}


def parse_blocks(path):
    """把 CSV 拆成 {'completion': [...], 'prediction': [...]}，每行是 dict。"""
    blocks, cur = {"completion": [], "prediction": []}, None
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = None
        for row in reader:
            if not row or not "".join(row).strip():
                cur, header = None, None
                continue
            first = row[0].strip()
            if "补全" in first:
                cur = "completion"
                continue
            if "预测" in first:
                cur = "prediction"
                continue
            if first == "方法":
                header = [c.strip() for c in row]
                continue
            if cur is None or header is None:
                continue
            if len(row) < len(header):
                continue
            rec = {header[i]: row[i].strip() for i in range(len(header))}
            blocks[cur].append(rec)
    return blocks


def series_of(rec, metric):
    """取某方法在 10/30/50 下的某个指标，返回长度 3 的数组。"""
    out = []
    for r in RATES:
        raw = rec.get(f"{r}% {metric}", "nan")
        try:
            out.append(float(raw))
        except ValueError:
            out.append(np.nan)
    if not np.isfinite(out).any():
        raise KeyError(f"{rec.get('方法')} 缺 {metric} 指标（列 {list(rec.keys())[:3]}...）")
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["completion", "prediction"],
                    default="completion")
    ap.add_argument("--methods", default="",
                    help="只画这些方法，逗号分隔；默认全部")
    args = ap.parse_args()

    blocks = parse_blocks(CSV_PATH)
    recs = blocks[args.task]
    if not recs:
        raise RuntimeError(f"没解析到 {args.task} 段，检查 {CSV_PATH}")

    names = [r["方法"] for r in recs]
    if args.methods:
        want = [m.strip() for m in args.methods.split(",") if m.strip()]
        picked = [n for n in names if n in want]
        if not picked:
            raise ValueError(f"没有匹配的方法，可选: {names}")
    else:
        picked = names

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "mathtext.fontset": "stix",
        "font.size": 12,
        "axes.labelsize": 14,
        "axes.titlesize": 15,
        "legend.fontsize": 10.5,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.6))
    for rec in recs:
        name = rec["方法"]
        if args.methods and name not in picked and "Ours" not in name:
            continue
        style = dict(color=PALETTE.get(name, "#444444"), lw=1.6, ls="--",
                     marker="o", ms=6)
        if "Ours" in name:
            style.update(color=PALETTE["Ours (联合训练)"], lw=2.8, ls="-",
                         marker="*", ms=13, zorder=6)
        label = LABELS.get(name, name)
        ax1.plot(RATES, series_of(rec, "MAE"), label=label, **style)
        ax2.plot(RATES, series_of(rec, "RMSE"), label=label, **style)

    task_cn = "Completion" if args.task == "completion" else "Prediction"
    ax1.set_title(f"(a) MAE vs missing rate ({task_cn})", pad=10, fontweight="bold")
    ax1.set_xlabel("Missing rate (%)")
    ax1.set_ylabel("MAE [m/s]")
    ax2.set_title(f"(b) RMSE vs missing rate ({task_cn})", pad=10, fontweight="bold")
    ax2.set_xlabel("Missing rate (%)")
    ax2.set_ylabel("RMSE [m/s]")
    for ax in (ax1, ax2):
        ax.set_xticks(RATES)
        ax.set_xticklabels([f"{r}%" for r in RATES])
        ax.grid(True, ls="--", alpha=0.5)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(6, len(labels)),
               bbox_to_anchor=(0.5, -0.02), frameon=True, edgecolor="#CCCCCC")
    fig.subplots_adjust(wspace=0.28, bottom=0.22)

    os.makedirs(OUT_DIR, exist_ok=True)
    name_out = f"metrics_vs_missing_rate_{args.task}"
    for ext in ("png", "pdf", "svg"):
        fig.savefig(os.path.join(OUT_DIR, f"{name_out}.{ext}"), dpi=300,
                    bbox_inches="tight")
    plt.close(fig)
    print("[ok] 图已保存:", os.path.join(OUT_DIR, f"{name_out}.png"))
    for rec in recs:
        if args.methods and rec["方法"] not in picked and "Ours" not in rec["方法"]:
            continue
        print(f"  {rec['方法']:22s} MAE={series_of(rec, 'MAE')} "
              f"RMSE={series_of(rec, 'RMSE')}")


if __name__ == "__main__":
    main()
