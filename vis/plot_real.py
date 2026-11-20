# -*- coding: utf-8 -*-
"""PPI 极坐标补全主图：Ground Truth / Ours(Joint)。

Ground Truth 面板为完整真值场，红色虚线框标出人工挖孔缺失区；
Ours 面板展示补全结果（人工挖孔 + 硬件坏射线均已补全）。

数据来自 vis/export_data.py 导出的统一 npy：
  clean_test30.npy          真值（完整观测，含人工挖孔区）
  ours_joint_test30.npy     Ours 联合训练补全（人工挖孔 + 坏射线已补）
  ours_separate_test30.npy  分离训练补全（作为对比算法）
  mask_test30.npy           人工结构楔形掩码（bool）
  observed_test30.npy       观测（真实无效区为 NaN）

用法（gan 环境，需 pyart）：
  D:\\software\\Anaconda\\envs\\gan\\python.exe vis\\plot_real.py
  ... vis\\plot_real.py --window 12
  ... vis\\plot_real.py --ours separate
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyart
from scipy import ndimage

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "vis", "data")

ORI_H, ORI_W = 85, 125

AZ_DEG = np.linspace(0, 360, ORI_W, endpoint=False)
RANGE_KM = 0.66 + 0.030 * np.arange(ORI_H)
BAD_RAYS = [73, 74, 75]
ELEV_DEG = 3.0

OURS_LABEL = {
    "joint": "Ours (Joint)",
    "joint_vfill": "Ours (Joint, vfill)",
    "separate": "Ours (Separate)",
}


def load(name):
    return np.load(os.path.join(DATA_DIR, f"{name}.npy"))


def make_radar(field, az, ranges_km):
    n_rays, n_gates = field.shape
    return pyart.core.Radar(
        scan_type="ppi",
        time={"units": "seconds", "data": np.arange(n_rays, dtype="float32")},
        _range={"units": "meters", "data": (ranges_km * 1000.0).astype("float32")},
        latitude={"data": np.array([0.0])},
        longitude={"data": np.array([0.0])},
        altitude={"data": np.array([0.0])},
        sweep_number={"data": np.array([0], dtype="int32")},
        sweep_mode={"data": np.array(["ppi"], dtype=object)},
        sweep_start_ray_index={"data": np.array([0], dtype="int32")},
        sweep_end_ray_index={"data": np.array([n_rays - 1], dtype="int32")},
        azimuth={"data": az.astype("float32")},
        elevation={"data": np.full(n_rays, ELEV_DEG, dtype="float32")},
        fixed_angle={"data": np.array([ELEV_DEG], dtype="float32")},
        fields={"velocity": {
            "data": np.ma.masked_invalid(field.astype("float32")),
            "long_name": "radial_velocity",
            "units": "m/s",
            "standard_name": "radial_velocity",
        }},
        metadata={},
    )


def plot_one(ax, field, title, vlim, cbar=True, compact=False):
    radar = make_radar(field, AZ_DEG, RANGE_KM - RANGE_KM[0])
    display = pyart.graph.RadarDisplay(radar)
    display.plot_ppi(
        "velocity", sweep=0, ax=ax,
        vmin=-vlim, vmax=vlim,
        cmap="jet", title="", colorbar_label="Vr [m/s]",
        colorbar_flag=cbar if cbar else None,
        title_flag=False,
        rasterized=True,
    )
    if compact:
        ax.set_title(title, fontsize=8, pad=4, y=1.10)
        ax.set_xlabel("East-West [km]", fontsize=7, labelpad=2)
        ax.set_ylabel("North-South [km]", fontsize=7, labelpad=2)
        ax.tick_params(labelsize=7)
        ax.set_aspect("auto")
    else:
        ax.set_title(title, fontsize=10, pad=6)
    km = (RANGE_KM[-1] - RANGE_KM[0])
    display.set_limits(xlim=[-km, km], ylim=[-km, km])


def mask_to_nan(field, mask):
    """把人工挖孔区置为 NaN，让各方法面板只剩真实观测（洞是空的）。"""
    out = field.copy()
    out[mask] = np.nan
    return out


def mask_bbox(mask, pad=3):
    """遮挡区的 (row0, row1, col0, col1)，用于局部放大；跨 0/360 时按未环绕处理。"""
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    if len(rows) == 0 or len(cols) == 0:
        return None
    r0 = max(int(rows.min()) - pad, 0)
    r1 = min(int(rows.max()) + pad + 1, mask.shape[0])
    c0 = max(int(cols.min()) - pad, 0)
    c1 = min(int(cols.max()) + pad + 1, mask.shape[1])
    return r0, r1, c0, c1


def plot_zoom(ax, field, mask, title, vlim, bbox, keep_fill=False):
    """局部放大：矩形裁剪；非真值面板把遮挡区置 NaN，洞与补全一览可见。"""
    r0, r1, c0, c1 = bbox
    sub = field[r0:r1, c0:c1].copy()
    subm = mask[r0:r1, c0:c1]
    if not keep_fill:
        sub[subm] = np.nan
    im = ax.imshow(sub.T, cmap="jet", vmin=-vlim, vmax=vlim,
                   origin="lower", aspect="auto", interpolation="nearest")
    ax.set_title(title, fontsize=8, pad=4)
    ax.set_xlabel("range idx", fontsize=7, labelpad=2)
    ax.set_ylabel("azimuth idx", fontsize=7, labelpad=2)
    ax.tick_params(labelsize=6)
    return im


def mark_bad_rays(ax, color="white"):
    r = RANGE_KM[-1] - RANGE_KM[0]
    for k in BAD_RAYS:
        if 0 <= k < ORI_W:
            a = np.deg2rad(AZ_DEG[k])
            ax.plot([0, r * np.sin(a)], [0, r * np.cos(a)],
                    "--", color=color, linewidth=0.8, alpha=0.6)


def outline_mask(ax, mask, color="red", lw=1.3, alpha=0.85):
    """只画遮挡区轮廓线，框内不再填充，避免误导。

    旧实现逐行把掩码段的起点/终点两两配对画 Polygon，配对在跨 0/360
    接缝以及相邻楔形交错时会错位，叠出横跨圆盘的退化四边形，表现为
    正北方向一条实心红楔。这里改为先做连通域标注，再沿每个连通域的
    最左/最右边界射线连成闭合折线，轮廓贴合真实楔形边界。
    """
    m = mask.astype(bool)
    labels, n = ndimage.label(m)
    r_km = RANGE_KM - RANGE_KM[0]
    for k in range(1, n + 1):
        comp = labels == k
        edge = comp & ~ndimage.binary_erosion(comp)
        rows, cols = np.where(edge)
        if len(rows) == 0:
            continue
        r_min, r_max = rows.min(), rows.max()
        pts = []
        # 上行：每根 range 射线取该连通域最左方位
        for i in range(r_min, r_max + 1):
            sel = cols[rows == i]
            if len(sel):
                az = AZ_DEG[sel.min()]
                pts.append((r_km[i] * np.sin(np.deg2rad(az)),
                            r_km[i] * np.cos(np.deg2rad(az))))
        # 下行：逆序取最右方位，闭合折线
        for i in range(r_max, r_min - 1, -1):
            sel = cols[rows == i]
            if len(sel):
                az = AZ_DEG[sel.max()]
                pts.append((r_km[i] * np.sin(np.deg2rad(az)),
                            r_km[i] * np.cos(np.deg2rad(az))))
        if len(pts) >= 3:
            ax.add_patch(plt.Polygon(pts, fill=False, edgecolor=color,
                                     linewidth=lw, linestyle="--",
                                     alpha=alpha, joinstyle="miter"))


def plot_zoom_panels(args, w, clean, obs, ours, comp, methods, targets,
                     vlim, mask, tag):
    """遮挡区打 NaN + 局部放大：各方法在同一裁剪窗内并排对比。"""
    bbox = mask_bbox(mask, pad=args.zoom_pad)
    if bbox is None:
        raise ValueError("该窗口没有遮挡区")

    fields = [
        ("Ground Truth", clean),
        ("Observed (mask=NaN)", obs),
        ("Ours (Joint)", ours),
    ]
    for name in targets:
        if name in methods:
            fields.append((name, comp[methods.index(name)][w]))

    # 在不超过 --cols 的候选里选“空格最少、行数最少”的布局，避免孤面板
    n = len(fields)
    ncol = min(args.cols, n)
    best = None
    for c in range(1, min(args.cols, n) + 1):
        r = int(np.ceil(n / c))
        key = (r, r * c - n, -c)  # 行数最少 → 空格最少 → 列更宽
        if best is None or key < best[0]:
            best = (key, c, r)
    _, ncol, nrow = best
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.3 * ncol, 2.9 * nrow))
    fig.subplots_adjust(hspace=0.38, wspace=0.24)
    axes = np.atleast_2d(axes).ravel()

    last_im = None
    for ax, (title, field) in zip(axes, fields):
        # 只有 Observed 面板把洞挖空；真值和各方法都要看到补出来的值，否则没法比
        keep = not title.startswith("Observed")
        last_im = plot_zoom(ax, field, mask, title, vlim, bbox,
                            keep_fill=keep)
    for ax in axes[len(fields):]:
        ax.axis("off")

    r0, r1, c0, c1 = bbox
    sm = plt.cm.ScalarMappable(cmap="jet", norm=plt.Normalize(-vlim, vlim))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes.tolist(), fraction=0.035, pad=0.02,
                        shrink=0.85)
    cbar.set_label("Vr [m/s]", fontsize=8)

    fig.suptitle(
        f"Zoom on masked region | window={w} | azimuth {r0}-{r1} | "
        f"range {c0}-{c1} | missing={mask.mean() * 100:.1f}%",
        fontsize=12,
    )

    out = args.out or os.path.join(
        ROOT, "vis", f"ppi_zoom_w{w}_r{int(args.rate * 100)}.png")
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("[ok] saved:", out)


def main_compare(args):
    """对比图：真值 / 观测 / Ours(联合) / 各对比方法，多面板一行或网格。"""
    tag = f"test{int(round(args.rate * 100))}"
    clean_all = load(f"clean_{tag}")
    mask_all = load(f"mask_{tag}")
    obs_all = load(f"observed_{tag}")

    n = min(len(clean_all), len(mask_all))
    w = args.window % n

    clean = clean_all[w]
    mask = mask_all[w]
    obs = obs_all[w]
    ours = load(f"ours_{args.ours}_{tag}")[w]

    # 导出的 observed 只含真实无效值（约占 2%），人工挖孔要按 mask 补成 NaN 才看得出洞
    obs_show = mask_to_nan(obs, mask)

    comp_file = os.path.join(DATA_DIR, f"compare_{tag}.npy")
    if not os.path.exists(comp_file):
        raise FileNotFoundError(f"缺少 {comp_file}，先跑 vis/export_data.py")
    comp = np.load(comp_file)
    with open(os.path.join(DATA_DIR, "compare_methods.json"), encoding="utf-8") as f:
        methods = json.load(f)

    valid = np.abs(clean[np.isfinite(clean)])
    vlim = float(np.percentile(valid, 99))

    panels = [
        ("Ground Truth (full field)", clean, False),
        ("Observed (NaN = invalid)", obs_show, True),
        (OURS_LABEL[args.ours], ours, True),
    ]
    targets = args.methods.split(",") if args.methods else methods
    for name in targets:
        if name in methods:
            panels.append((name, comp[methods.index(name)][w], True))

    if args.zoom:
        return plot_zoom_panels(args, w, clean, obs, ours, comp, methods,
                                targets, vlim, mask, tag)

    # 缺失几何由 Observed 面板的白区表达；掩码是多扇区碎片，逐块描红会糊满整盘
    ncol = args.cols
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 3.7 * nrow))
    fig.subplots_adjust(hspace=0.42, wspace=0.30)
    axes = np.atleast_2d(axes).ravel()

    for ax, (title, field, _) in zip(axes, panels):
        plot_one(ax, field.T, title, vlim, cbar=False, compact=True)
        mark_bad_rays(ax)

    for ax in axes[len(panels):]:
        ax.axis("off")

    sm = plt.cm.ScalarMappable(cmap="jet",
                               norm=plt.Normalize(-vlim, vlim))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes.tolist(), fraction=0.03, pad=0.02,
                        shrink=0.9)
    cbar.set_label("Vr [m/s]")

    fig.suptitle(
        f"Wind Lidar PPI Velocity Completion | window={w} | "
        f"{ORI_H}x{ORI_W} | missing={mask.mean() * 100:.1f}%",
        fontsize=13,
    )

    out = args.out or os.path.join(ROOT, "vis",
                                   f"ppi_compare_w{w}_r{int(args.rate*100)}.png")
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("[ok] saved:", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=0)
    ap.add_argument("--ours", choices=["joint", "separate", "joint_vfill"], default="joint",
                    help="joint=旧 recon 口径权重；joint_vfill=只填孔口径重训的权重（主结果用它）")
    ap.add_argument("--rate", type=float, default=0.30,
                    help="结构缺失率，需与 export_data 的 --rate 一致")
    ap.add_argument("--compare", action="store_true",
                    help="出对比图（真值/观测/Ours/各对比方法，多面板）")
    ap.add_argument("--cols", type=int, default=4, help="对比图每行面板数")
    ap.add_argument("--methods", default="",
                    help="对比图只画指定方法，逗号分隔，默认全部")
    ap.add_argument("--zoom", action="store_true",
                    help="遮挡区打 NaN 并局部放大对比")
    ap.add_argument("--zoom_pad", type=int, default=4,
                    help="局部放大时四周额外留的像素")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if args.compare or args.zoom:
        main_compare(args)
        return

    tag = f"test{int(round(args.rate * 100))}"
    clean_all = load(f"clean_{tag}")
    mask_all = load(f"mask_{tag}")
    obs_all = load(f"observed_{tag}")

    n = min(len(clean_all), len(mask_all))
    w = args.window % n

    clean = clean_all[w]
    mask = mask_all[w]
    obs = obs_all[w]
    ours = load(f"ours_{args.ours}_{tag}")[w]

    valid = np.abs(clean[np.isfinite(clean)])
    vlim = float(np.percentile(valid, 99))

    obs_show = mask_to_nan(obs, mask)
    panels = [
        ("Ground Truth (full field)", clean),
        ("Observed (NaN = missing)", obs_show),
        (OURS_LABEL[args.ours], ours),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.4))

    for ax, (title, field) in zip(axes, panels):
        plot_one(ax, field.T, title, vlim)
        mark_bad_rays(ax)

    fig.suptitle(
        f"Wind Lidar PPI Velocity Completion | window={w} | "
        f"{ORI_H}x{ORI_W} | |Vr| P99={vlim:.1f} m/s | missing={mask.mean() * 100:.1f}%",
        fontsize=13,
    )
    fig.tight_layout()

    out = args.out or os.path.join(
        ROOT, "vis", f"ppi_main_w{w}_{args.ours}.png")
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("[ok] saved:", out)


if __name__ == "__main__":
    main()