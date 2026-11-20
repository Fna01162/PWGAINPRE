# -*- coding: utf-8 -*-
"""时序预测演变图（Fig 5）：Ground Truth 与各方法在 t+1 / t+3 / t+5 的预测场对比。

数据（全部 vis/data，单位 m/s）：
  gtseq_test{rate}.npy          [N,3,85,125]  未来真值，第 1 维固定 t+1/t+3/t+5
  predseq_{name}_test{rate}.npy [N,3,85,125]  各方法的预测（同一冻结预测器 P，
                               只换补全输入，见 vis/export_seq.py 的说明）

行 = 方法（GT 置顶，Ours 紧随），列 = t+1 / t+3 / t+5；每格右下标注
该帧 MAE（对真值，m/s）。色标全场共用，取 GT 的 |Vr| P99 对称。

用法：
  python vis/sequeue_pre.py                     # 默认 window 5
  python vis/sequeue_pre.py --window 12 --methods biconvlstm,gain
  python vis/sequeue_pre.py --list              # 只打印有哪些 predseq 可用
"""
import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "vis", "data")
OUT_DIR = os.path.join(ROOT, "vis", "out")

STEPS = ("t+1", "t+3", "t+5")
LABELS = {
    "ours_joint": "PWGAIN-PRE (Ours)",
    "biconvlstm": "BiConvLSTM",
    "dsaunet": "DSA-UNet",
    "gain": "GAIN",
    "cgan": "CGAN",
}


def load(name):
    return np.load(os.path.join(DATA_DIR, name))


def available(tag, suffix=""):
    names = []
    tail = f"_{tag}{suffix}.npy"
    for f in sorted(os.listdir(DATA_DIR)):
        if f.startswith("predseq_") and f.endswith(tail):
            names.append(f[len("predseq_"):-len(tail)])
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rate", type=float, default=0.30)
    ap.add_argument("--window", type=int, default=5)
    ap.add_argument("--methods", default="",
                    help="逗号分隔；默认用 data 里全部 predseq_*")
    ap.add_argument("--suffix", default="",
                    help="文件名后缀，如 _5step（读 per-method 5 步预测器导出的结果）")
    ap.add_argument("--ours-file", default="",
                    help="Ours 行用的 npy 文件名（覆盖 --suffix）。"
                         "vfill 重训后：predseq_ours_joint_test30_5step_vfill.npy")
    ap.add_argument("--out", default="")
    ap.add_argument("--list", action="store_true", help="只打印可用方法")
    args = ap.parse_args()

    tag = f"test{int(round(args.rate * 100))}"
    names = available(tag, args.suffix)
    if not names:
        raise FileNotFoundError(f"vis/data 下没有 predseq_*_{tag}{args.suffix}.npy")
    if args.list:
        print("可用方法:", ", ".join(names))
        return

    targets = [m.strip() for m in args.methods.split(",") if m.strip()] or names
    missing = [m for m in targets if m not in names]
    if missing:
        raise ValueError(f"没有 {missing} 的 predseq 文件，可用: {names}")

    gt = load(f"gtseq_{tag}.npy")
    n = gt.shape[0]
    w = args.window % n
    gt_w = gt[w]                                     # [3,H,W]

    rows = [("Ground Truth", gt_w)]
    order = (["ours_joint"] if "ours_joint" in targets else []) + \
            [m for m in targets if m != "ours_joint"]
    for m in order:
        fn = args.ours_file if (m == "ours_joint" and args.ours_file) \
            else f"predseq_{m}_{tag}{args.suffix}.npy"
        if not os.path.exists(os.path.join(DATA_DIR, fn)):
            raise FileNotFoundError(f"缺 {fn}")
        rows.append((LABELS.get(m, m), load(fn)[w]))

    finite = gt_w[np.isfinite(gt_w)]
    vlim = float(np.percentile(np.abs(finite), 99))

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "mathtext.fontset": "stix",
        "font.size": 11,
    })

    nrow, ncol = len(rows), len(STEPS)
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.3 * ncol, 2.75 * nrow))
    axes = np.atleast_2d(axes)

    last_im = None
    for i, (label, grids) in enumerate(rows):
        for j in range(ncol):
            ax = axes[i, j]
            f = grids[j].copy()
            f[~np.isfinite(f)] = np.nan
            last_im = ax.imshow(f, cmap="jet", vmin=-vlim, vmax=vlim,
                                origin="lower", aspect="auto", interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(f"Forecast {STEPS[j]}", fontweight="bold", fontsize=13, pad=7)
            if j == 0:
                ax.set_ylabel(label, fontweight="bold", fontsize=12, labelpad=8)
            if i > 0:
                reg = np.isfinite(f) & np.isfinite(gt_w[j])
                if reg.any():
                    mae = float(np.abs(f - gt_w[j])[reg].mean())
                    ax.text(0.97, 0.04, f"MAE {mae:.2f}", transform=ax.transAxes,
                            ha="right", va="bottom", fontsize=8, color="black",
                            bbox=dict(fc="white", ec="none", alpha=0.75, pad=1.6))
            for s in ax.spines.values():
                s.set_linewidth(0.6)

    fig.subplots_adjust(right=0.9, hspace=0.12, wspace=0.05)
    cbar_ax = fig.add_axes([0.915, 0.15, 0.018, 0.7])
    cbar = fig.colorbar(last_im, cax=cbar_ax)
    cbar.set_label(r"$V_r$ [m/s]", fontsize=11)

    fig.suptitle(f"Forecast sequence | window={w} | "
                 f"{int(round(args.rate * 100))}% missing | |Vr| P99={vlim:.1f} m/s",
                 fontsize=13)

    os.makedirs(OUT_DIR, exist_ok=True)
    if args.out:
        fig.savefig(args.out, dpi=200, bbox_inches="tight")
        print("[ok] 图已保存:", args.out)
    else:
        for ext in ("png", "pdf", "svg"):
            fig.savefig(os.path.join(OUT_DIR, f"sequence_forecast.{ext}"),
                        dpi=300, bbox_inches="tight")
        print("[ok] 图已保存:", os.path.join(OUT_DIR, "sequence_forecast.png"))
    plt.close(fig)


if __name__ == "__main__":
    main()
