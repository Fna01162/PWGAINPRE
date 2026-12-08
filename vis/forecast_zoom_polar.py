# -*- coding: utf-8 -*-
"""预测结果对比图 —— 极坐标 PPI 版本（与矩形网格版 forecast_zoom_preview.py 并列）。

版式与矩形版一致：行=预测步长，列=模型，首列为观测；上幅全场，下幅两块放大。
区别仅在上幅全场：以方位角为角度、距离门为半径做极坐标 pcolormesh，
两个细节区用扇形（径向边 + 圆弧）框出；下幅放大块仍为矩形裁剪，便于逐像素对比。

数据（vis/data）：
  observed_test30.npy            [N,H,W]
  gtseq_test30.npy               [N,3,H,W]
  predseq_{name}_test30.npy      [N,3,H,W]

用法：
  python vis/forecast_zoom_polar.py
  python vis/forecast_zoom_polar.py --sample 51
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "vis", "data")
OUT_DIR = os.path.join(ROOT, "vis", "out")

STEPS = ["t+1", "t+3", "t+5"]
METHODS = [
    ("observed", "Observed"),
    ("gain", "GAIN"),
    ("biconvlstm", "BiConvLSTM"),
    ("dsaunet", "DSA-UNet"),
    ("cgan", "CGAN"),
    ("ours_joint", "PWGAIN-PRE (Ours)"),
]
# 两个细节放大框：(row, col, height, width)；顺序=左放大块、右放大块
BOXES = [(63, 0, 20, 26), (42, 42, 20, 26)]


def load(tag, sample):
    gt = np.load(os.path.join(DATA_DIR, f"gtseq_{tag}.npy"))[sample]
    obs = np.load(os.path.join(DATA_DIR, f"observed_{tag}.npy"))[sample]
    preds = {}
    for key, _ in METHODS:
        if key == "observed":
            continue
        preds[key] = np.load(os.path.join(DATA_DIR, f"predseq_{key}_{tag}.npy"))[sample]
    return gt, obs, preds


def draw_polar(ax, field, vlim, draw_box=True):
    f = field.copy()
    f[~np.isfinite(f)] = np.nan
    H, W = f.shape
    theta = np.linspace(0, 2 * np.pi, W, endpoint=False)
    r = np.arange(H)
    Theta, R = np.meshgrid(theta, r)
    im = ax.pcolormesh(Theta, R, f, cmap="jet", vmin=-vlim, vmax=vlim,
                       shading="auto")
    ax.set_ylim(0, H - 1)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)  # 顺时针，雷达 PPI 习惯
    if draw_box:
        for (rr, cc, hh, ww) in BOXES:
            th1 = cc / W * 2 * np.pi
            th2 = (cc + ww) / W * 2 * np.pi
            rin, rout = rr, rr + hh
            tt = np.linspace(th1, th2, 40)
            ax.plot([th1, th1], [rin, rout], color="white", lw=1.4)
            ax.plot([th2, th2], [rin, rout], color="white", lw=1.4)
            ax.plot(tt, [rout] * len(tt), color="white", lw=1.4)
            ax.plot(tt, [rin] * len(tt), color="white", lw=1.4)
    return im, f


def draw_zoom(ax, field, vlim, box):
    rr, cc, hh, ww = box
    patch = field[rr:rr + hh, cc:cc + ww]
    ax.imshow(patch, cmap="jet", vmin=-vlim, vmax=vlim, origin="lower",
              aspect="auto", interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="test30")
    ap.add_argument("--sample", type=int, default=51)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    gt, obs, preds = load(args.tag, args.sample)
    vlim = float(np.percentile(np.abs(gt[np.isfinite(gt)]), 99))

    plt.rcParams.update({
        "font.family": ["Times New Roman", "Microsoft YaHei"],
        "mathtext.fontset": "stix",
        "font.size": 11,
    })

    ncol = len(METHODS)
    nrow = len(STEPS)
    fig = plt.figure(figsize=(2.7 * ncol, 3.3 * nrow))
    outer = fig.add_gridspec(nrow, ncol, hspace=0.25, wspace=0.12,
                             left=0.05, right=0.92, top=0.92, bottom=0.06)

    last_im = None
    for ri in range(nrow):
        for ci, (key, label) in enumerate(METHODS):
            field = obs if key == "observed" else preds[key][ri]
            inner = outer[ri, ci].subgridspec(2, 1, height_ratios=[1.7, 0.72], hspace=0.16)
            ax_full = fig.add_subplot(inner[0, 0], projection="polar")
            last_im, f = draw_polar(ax_full, field, vlim, draw_box=True)

            if ri == 0:
                ax_full.set_title(label, fontweight="bold", fontsize=10.5, pad=8)
            if ci == 0:
                ax_full.set_ylabel(STEPS[ri], fontweight="bold", labelpad=10)

            if key != "observed":
                reg = np.isfinite(field) & np.isfinite(gt[ri])
                if reg.any():
                    mae = float(np.abs(field - gt[ri])[reg].mean())
                    ax_full.text(0.96, 0.04, f"MAE {mae:.2f}",
                                 transform=ax_full.transAxes,
                                 ha="right", va="bottom", fontsize=7.5, color="black",
                                 bbox=dict(fc="white", ec="none", alpha=0.75, pad=1.4))

            ax_zoom = fig.add_subplot(inner[1, 0])
            ax_zoom.set_xticks([]); ax_zoom.set_yticks([])
            for s in ax_zoom.spines.values():
                s.set_visible(False)
            for bi, box in enumerate(BOXES):
                inx = ax_zoom.inset_axes([0.02 + bi * 0.5, 0.0, 0.46, 1.0])
                draw_zoom(inx, f, vlim, box)

    cbar_ax = fig.add_axes([0.935, 0.15, 0.016, 0.7])
    cbar = fig.colorbar(last_im, cax=cbar_ax)
    cbar.set_label(r"$V_r$ [m/s]", fontsize=10)

    fig.suptitle(f"Forecast comparison (PPI polar) | sample {args.sample} | "
                 f"|Vr| P99={vlim:.1f} m/s", fontsize=12)

    os.makedirs(OUT_DIR, exist_ok=True)
    if args.out:
        fig.savefig(args.out, dpi=200, bbox_inches="tight")
        print("[ok] 图已保存:", args.out)
    else:
        for ext in ("png", "pdf", "svg"):
            fig.savefig(os.path.join(OUT_DIR, f"forecast_zoom_polar.{ext}"),
                        dpi=300, bbox_inches="tight")
        print("[ok] 图已保存:", os.path.join(OUT_DIR, "forecast_zoom_polar.png"))
    plt.close(fig)


if __name__ == "__main__":
    main()
