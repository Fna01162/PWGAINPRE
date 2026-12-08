# -*- coding: utf-8 -*-
"""预测结果对比图（样版）：行=预测步长，列=模型，首列为观测场。

版式：
  列：Observed | GAIN | BiConvLSTM | DSA-UNet | CGAN | PWGAIN-PRE (Ours)
  行：t+1 / t+3 / t+5（Observed 列跨三行合并，只显示一次历史观测）
  每个模型单元格：
    上幅：整幅 PPI 场，实线方框圈出两个高频细节区；
    下幅：左右两块对应放大；虚线箭头从全场方框指向对应放大块。

数据（vis/data）：
  observed_test30.npy            [N,H,W]   历史观测（缺失处按 mask 置空）
  mask_test30.npy                [N,H,W]   True=缺失
  gtseq_test30.npy               [N,3,H,W] 未来真值（色标与 MAE）
  predseq_{name}_test30.npy      [N,3,H,W] 各方法预测

用法：
  python vis/forecast_zoom_preview.py
  python vis/forecast_zoom_preview.py --sample 51
"""
import argparse
import os

import matplotlib.patches as mpatches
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


def draw_full(ax, field, vlim, draw_box=True):
    f = field.copy()
    f[~np.isfinite(f)] = np.nan
    im = ax.imshow(f, cmap="jet", vmin=-vlim, vmax=vlim, origin="lower",
                   aspect="auto", interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.6)
    if draw_box:
        for (r, c, h, w) in BOXES:
            ax.add_patch(mpatches.Rectangle((c, r), w, h, fill=False,
                         edgecolor="red", linestyle="-", linewidth=1.8))
    return im, f


def draw_zoom(ax, field, vlim, box):
    r, c, h, w = box
    patch = field[r:r + h, c:c + w]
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
    fig = plt.figure(figsize=(2.5 * ncol, 3.1 * nrow))
    outer = fig.add_gridspec(nrow, ncol, hspace=0.22, wspace=0.10,
                             left=0.06, right=0.92, top=0.92, bottom=0.06)

    last_im = None
    for ri in range(nrow):
        for ci, (key, label) in enumerate(METHODS):
            field = obs if key == "observed" else preds[key][ri]
            inner = outer[ri, ci].subgridspec(2, 1, height_ratios=[1.7, 0.72], hspace=0.16)
            ax_full = fig.add_subplot(inner[0, 0])
            last_im, f = draw_full(ax_full, field, vlim, draw_box=True)

            if ri == 0:
                ax_full.set_title(label, fontweight="bold", fontsize=10.5, pad=5)
            if ci == 0:
                ax_full.set_ylabel(STEPS[ri], fontweight="bold", labelpad=6)

            # MAE（模型格对 GT 该步；观测格不计算）
            if key != "observed":
                reg = np.isfinite(field) & np.isfinite(gt[ri])
                if reg.any():
                    mae = float(np.abs(field - gt[ri])[reg].mean())
                    ax_full.text(0.96, 0.04, f"MAE {mae:.2f}", transform=ax_full.transAxes,
                                 ha="right", va="bottom", fontsize=7.5, color="black",
                                 bbox=dict(fc="white", ec="none", alpha=0.75, pad=1.4))

            # 下幅：左右两块小放大
            ax_zoom = fig.add_subplot(inner[1, 0])
            ax_zoom.set_xticks([]); ax_zoom.set_yticks([])
            for s in ax_zoom.spines.values():
                s.set_visible(False)
            for bi, box in enumerate(BOXES):
                r, c, h, w = box
                inx = ax_zoom.inset_axes([0.02 + bi * 0.5, 0.0, 0.46, 1.0])
                draw_zoom(inx, f, vlim, box)
                # 虚线箭头：全场方框底边中点 -> 放大块顶边中点
                ax_full.annotate(
                    "", xy=((c + w / 2) / f.shape[1], r / f.shape[0]),
                    xycoords="axes fraction",
                    xytext=(0.02 + bi * 0.5 + 0.23, 0.0),
                    textcoords=ax_zoom.transAxes,
                    arrowprops=dict(arrowstyle="-", linestyle="--",
                                    color="red", lw=1.0))

    cbar_ax = fig.add_axes([0.935, 0.15, 0.016, 0.7])
    cbar = fig.colorbar(last_im, cax=cbar_ax)
    cbar.set_label(r"$V_r$ [m/s]", fontsize=10)

    fig.suptitle(f"Forecast comparison | sample {args.sample} | "
                 f"|Vr| P99={vlim:.1f} m/s", fontsize=12)

    os.makedirs(OUT_DIR, exist_ok=True)
    if args.out:
        fig.savefig(args.out, dpi=200, bbox_inches="tight")
        print("[ok] 图已保存:", args.out)
    else:
        for ext in ("png", "pdf", "svg"):
            fig.savefig(os.path.join(OUT_DIR, f"forecast_zoom_preview.{ext}"),
                        dpi=300, bbox_inches="tight")
        print("[ok] 图已保存:", os.path.join(OUT_DIR, "forecast_zoom_preview.png"))
    plt.close(fig)


if __name__ == "__main__":
    main()
