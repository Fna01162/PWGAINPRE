# -*- coding: utf-8 -*-
"""观测 vs 补全 的二维密度散点图（真实数据版）。

横轴 = 真值（clean_test30.npy），纵轴 = 方法补全值，只统计
"人工遮挡区 ∩ 真实有效区 ∩ 两侧都有限" 的像素，每条曲线标注
MAE / RMSE / R² / CC。数据来自 vis/data/ 的导出 npy，不再造数。

用法：
  python vis/scatter.py
  python vis/scatter.py --methods gain,dsaunet,biconvlstm --rate 0.30
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "vis", "data")
OUT_DIR = os.path.join(ROOT, "vis", "out")

LABELS = {
    "zero": "Zero-filling",
    "linear": "Linear interp",
    "knn": "KNN",
    "brits": "BRITS",
    "saits": "SAITS",
    "hess": "HESS",
    "biconvlstm": "Bi-ConvLSTM",
    "cgan": "CGAN (U-Net++)",
    "dsaunet": "DSA-UNet",
    "gain": "GAIN",
    "ours_joint": "PWGAIN-PRE (Ours)",
}


def load(name):
    return np.load(os.path.join(DATA_DIR, f"{name}.npy"))


def metrics(gt, pd):
    res = pd - gt
    ss_res = float((res ** 2).sum())
    ss_tot = float(((gt - gt.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / (ss_tot + 1e-12)
    cc = float(np.corrcoef(gt, pd)[0, 1]) if gt.size > 1 else np.nan
    return (float(np.abs(res).mean()), float(np.sqrt((res ** 2).mean())), r2, cc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rate", type=float, default=0.30)
    ap.add_argument("--ours", default="ours_joint",
                    help="Ours 的 npy 前缀。ours_joint=旧 recon 权重；"
                         "ours_joint_vfill=只填孔口径重训的权重（主结果）")
    ap.add_argument("--methods", default="",
                    help="要对比的基线，逗号分隔；默认空（只画 Ours）。"
                         "基线挖孔与我们不同源，给了基线时会自动改用"
                         "“所有方法都真正填过的公共区”，见打印的覆盖率")
    ap.add_argument("--window", type=int, default=-1,
                    help="只用某一个窗口；默认 -1 = 69 窗全部")
    ap.add_argument("--out", default="", help="只出一张图到指定路径（自检用），默认出 png/pdf/svg")
    args = ap.parse_args()

    tag = f"test{int(round(args.rate * 100))}"
    clean = load(f"clean_{tag}")
    obs = load(f"observed_{tag}")
    mask = load(f"mask_{tag}") > 0.5
    valid = load(f"valid_{tag}") > 0.5
    ours = load(f"{args.ours}_{tag}")
    print(f"[info] Ours 数据 = {args.ours}_{tag}.npy")
    comp = load(f"compare_{tag}")
    with open(os.path.join(DATA_DIR, "compare_methods.json"), encoding="utf-8") as f:
        methods = json.load(f)

    targets = [m.strip() for m in args.methods.split(",") if m.strip()]
    bad = [m for m in targets if m not in methods]
    if bad:
        raise ValueError(f"compare_methods.json 里没有 {bad}，可选: {methods}")

    sel = slice(None) if args.window < 0 else slice(args.window, args.window + 1)

    series = {m: comp[methods.index(m)][sel] for m in targets}
    series["ours_joint"] = ours[sel]
    gt_all = clean[sel]
    base_reg = mask[sel] & valid[sel]

    if targets:
        # 基线是按自己的挖孔补的，只有"所有方法都真正改写过的像素"才可比
        common = base_reg.copy()
        for m in targets:
            filled = np.abs(series[m] - obs[sel]) > 1e-6
            common &= filled
        print(f"[info] 公共填充区占 mask∩valid 的 {100 * common[base_reg].mean():.2f}%")
        reg_all = common
    else:
        reg_all = base_reg

    # 坐标范围用真值 P99（Vr 有正负，取对称范围）
    gt_sel = gt_all[reg_all]
    gt_sel = gt_sel[np.isfinite(gt_sel)]
    vlim = float(np.percentile(np.abs(gt_sel), 99))

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "mathtext.fontset": "stix",
        "font.size": 12,
        "axes.labelsize": 13,
        "legend.fontsize": 12,
    })

    order = targets + ["ours_joint"]
    ncol = 2 if len(order) > 1 else 1
    nrow = int(np.ceil(len(order) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 5.0 * nrow))
    axes = np.atleast_2d(axes).ravel()
    h_last = None

    for ax, key in zip(axes, order):
        y = series[key]
        reg = reg_all & np.isfinite(gt_all) & np.isfinite(y)
        gt, pd = gt_all[reg], y[reg]
        h_last = ax.hist2d(gt, pd, bins=80, range=[[-vlim, vlim], [-vlim, vlim]],
                           cmap="jet", norm=LogNorm(vmin=1, vmax=max(10, gt.size // 50)))
        ax.plot([-vlim, vlim], [-vlim, vlim], color="black", lw=1.4, zorder=5)
        ax.set_xlim(-vlim, vlim)
        ax.set_ylim(-vlim, vlim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("Ground truth $V_r$ [m/s]")
        ax.set_ylabel("Completed $V_r$ [m/s]")
        mae, rmse, r2, cc = metrics(gt, pd)
        ax.set_title(f"({chr(97 + order.index(key))}) {LABELS.get(key, key)}",
                     fontweight="bold", pad=8)
        ax.text(0.04, 0.96,
                f"MAE {mae:.3f}\nRMSE {rmse:.3f}\n$R^2$ {r2:.3f}\nCC {cc:.3f}\nn={gt.size}",
                transform=ax.transAxes, va="top", ha="left", fontsize=10.5,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.85, ec="0.7"))
        ax.grid(True, ls="--", alpha=0.25)

    for ax in axes[len(order):]:
        ax.axis("off")

    if h_last is not None:
        cbar = fig.colorbar(h_last[3], ax=axes.tolist(), fraction=0.025, pad=0.02,
                            shrink=0.9)
        cbar.set_label("Point density (log)")

    region_txt = ("all-method filled region" if targets
                  else r"artificial gap $\cap$ valid")
    fig.suptitle(f"Observed vs completed $V_r$  |  {int(round(args.rate * 100))}% "
                 f"missing  |  {region_txt}", fontsize=13)
    fig.subplots_adjust(hspace=0.32, wspace=0.22)

    os.makedirs(OUT_DIR, exist_ok=True)
    if args.out:
        fig.savefig(args.out, dpi=200, bbox_inches="tight")
        print("[ok] 图已保存:", args.out)
    else:
        for ext in ("png", "pdf", "svg"):
            fig.savefig(os.path.join(OUT_DIR, f"scatter_density.{ext}"),
                        dpi=300, bbox_inches="tight")
        print("[ok] 图已保存:", os.path.join(OUT_DIR, "scatter_density.png"))
    plt.close(fig)
    for key in order:
        y = series[key]
        reg = reg_all & np.isfinite(gt_all) & np.isfinite(y)
        print(f"  {key:12s} MAE/RMSE/R2/CC = "
              f"{metrics(gt_all[reg], y[reg])}")


if __name__ == "__main__":
    main()
