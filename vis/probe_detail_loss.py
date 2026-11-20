# -*- coding: utf-8 -*-
"""探针：补全区的高频细节到底丢在哪一维（回答"为什么 PSD 上 Ours 不比基线好"）。

不改交付物，只打印数字：
 1. 洞内/洞外，方位向（W）与距离向（H）的一阶差分 RMS —— 直接量"细节振幅"；
 2. 洞内/洞外，方位向谱的中高频能量比（沿用 psd.py 的口径）；
 3. 洞边界两侧的台阶幅度 —— 基线比值偏高可能来自拼接缝，不是真实细节。

用法：python vis/probe_detail_loss.py [--ours ours_joint_vfill_test30]
"""
import argparse
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "vis", "data")


def load(n):
    return np.load(os.path.join(D, f"{n}.npy"))


def diff_rms(field, region, axis):
    """region 为 [69,85,125] bool，只统计相邻两点都在 region 内的差分。"""
    if axis == 1:      # 方位向（W 轴）
        d = field[:, :, 1:] - field[:, :, :-1]
        r = region[:, :, 1:] & region[:, :, :-1]
    else:              # 距离向（H 轴）
        d = field[:, 1:, :] - field[:, :-1, :]
        r = region[:, 1:, :] & region[:, :-1, :]
    d = np.where(r, d, np.nan)
    return float(np.sqrt(np.nanmean(d ** 2)))


def band_ratio(field, keep, lo=(1, 5), hi=(9, 25)):
    """keep=True 的方位列参与统计（其余置为该行均值，等于抹掉该处的起伏）。"""
    n_win, n_h, n_w = field.shape
    win = np.hanning(n_w)
    norm = np.sum(win ** 2)
    acc = np.zeros(n_w // 2 + 1)
    cnt = 0
    for w in range(n_win):
        for h in range(n_h):
            if int(keep[w, h].sum()) < 5:
                continue
            x = field[w, h].copy()
            x = np.where(keep[w, h], x, np.nanmean(x[keep[w, h]]))
            if not np.isfinite(x).all():
                continue
            x = (x - x.mean()) * win
            acc += (np.abs(np.fft.rfft(x)) ** 2) / (n_w * norm + 1e-12)
            cnt += 1
    if cnt == 0:
        return float("nan"), 0
    p = acc[1:] / cnt
    n = np.arange(1, p.size + 1)
    lm = (n >= lo[0]) & (n <= lo[1])
    hm = (n >= hi[0]) & (n <= hi[1])
    return float(p[hm].mean() / (p[lm].mean() + 1e-12)), cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", default="ours_joint_test30",
                    help="Ours 的 npy 前缀，主结果用 ours_joint_vfill_test30")
    args = ap.parse_args()
    clean = load("clean_test30")
    mask = load("mask_test30") > 0.5
    ours = load(args.ours)
    print(f"[info] Ours 数据 = {args.ours}.npy")
    comp = load("compare_test30")
    methods = __import__("json").load(open(os.path.join(D, "compare_methods.json"),
                                          encoding="utf-8"))
    print("数据形状 clean/mask/ours:", clean.shape, mask.shape, ours.shape,
          " compare:", comp.shape)

    hole = mask
    out = ~mask

    print("\n--- 一阶差分 RMS（细节振幅，m/s） ---")
    print(f"{'':<12}{'洞内 方位':>12}{'洞外 方位':>12}{'洞内 距离':>12}{'洞外 距离':>12}")
    rows = [("GT", clean), ("Ours", ours)]
    for i, m in enumerate(methods):
        rows.append((m, comp[i]))
    for name, f in rows:
        print(f"{name:<12}{diff_rms(f, hole, 1):>12.3f}{diff_rms(f, out, 1):>12.3f}"
              f"{diff_rms(f, hole, 0):>12.3f}{diff_rms(f, out, 0):>12.3f}")

    print("\n--- 方位向谱比值（只用洞内列 / 只用洞外列） ---")
    print(f"{'':<12}{'洞内 ratio':>12}{'洞内行数':>10}{'洞外 ratio':>12}{'洞外行数':>10}")
    for name, f in rows:
        r_in, c_in = band_ratio(f, hole)
        r_out, c_out = band_ratio(f, out)
        print(f"{name:<12}{r_in:>12.4f}{c_in:>10}{r_out:>12.4f}{c_out:>10}")

    print("\n--- 洞边界台阶（跨 mask 边界的相邻差分 RMS，m/s） ---")
    for name, f in rows:
        d = f[:, :, 1:] - f[:, :, :-1]
        edge = (mask[:, :, 1:] != mask[:, :, :-1])
        print(f"{name:<12}{float(np.sqrt(np.nanmean(np.where(edge, d, np.nan) ** 2))):>8.3f}")


if __name__ == "__main__":
    main()
