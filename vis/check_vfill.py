# -*- coding: utf-8 -*-
"""vfill 重训后的总验收：5 步预测全方法对比 + 补全 npy 与表 4-X 的一致性。

产物：vis/data/fig5_summary.csv（5 步 MAE 汇总，可直接贴论文）
      vis/out/fig5_summary.md（人读版）
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "compare"))

from common import cfg as ccfg
from common.data import build_windows

DATA = os.path.join(ROOT, "vis", "data")
OUT = os.path.join(ROOT, "vis", "out")
STEPS = [1, 3, 5]

FILES = [
    ("Ours (joint, vfill 重训)", "predseq_ours_joint_test30_5step_vfill.npy"),
    ("Ours (joint, 旧权重套新口径)", "predseq_ours_joint_test30_5step_fill.npy"),
    ("Ours (joint, recon 旧口径)", "predseq_ours_joint_test30_5step.npy"),
    ("gain", "predseq_gain_test30_5step.npy"),
    ("biconvlstm", "predseq_biconvlstm_test30_5step.npy"),
    ("cgan", "predseq_cgan_test30_5step.npy"),
    ("dsaunet", "predseq_dsaunet_test30_5step.npy"),
]


def main():
    ccfg.PRED_STEPS = 5
    tgt = int(ccfg.TARGET_FRAME)
    gt = np.load(os.path.join(DATA, "gtseq_test30.npy"))
    wins = build_windows("test", 0.30)
    n = min(len(gt), len(wins))
    holes = np.stack([wins[i]["art"][tgt] > 0.5 for i in range(n)])

    rows = []
    for label, fn in FILES:
        p = os.path.join(DATA, fn)
        if not os.path.exists(p):
            print(f"[skip] {label}: 缺 {fn}")
            continue
        a = np.load(p)[:n]
        vals, ins, outs = [], [], []
        for j in range(3):
            ok = np.isfinite(a[:, j]) & np.isfinite(gt[:n, j])
            d = np.abs(a[:, j] - gt[:n, j])
            vals.append(float(d[ok].mean()))
            ins.append(float(d[ok & holes].mean()))
            outs.append(float(d[ok & ~holes].mean()))
        rows.append((label, vals, ins, outs))

    print(f"\n{'方法':<34}{'t+1':>9}{'t+3':>9}{'t+5':>9}"
          f"{'t+1孔内':>10}{'t+1孔外':>10}")
    for label, v, ins, outs in rows:
        print(f"{label:<34}{v[0]:>9.4f}{v[1]:>9.4f}{v[2]:>9.4f}"
              f"{ins[0]:>10.4f}{outs[0]:>10.4f}")

    base = next((r for r in rows if r[0] == "gain"), None)
    ours = next((r for r in rows if "vfill 重训" in r[0]), None)
    if base and ours:
        print("\nOurs(vfill) 相对 gain 的改善：")
        for j, s in enumerate(STEPS):
            print(f"  t+{s}: {100 * (base[1][j] - ours[1][j]) / base[1][j]:.1f}%"
                  f"（孔内 {100 * (base[2][j] - ours[2][j]) / base[2][j]:.1f}%）")

    os.makedirs(OUT, exist_ok=True)
    csv_path = os.path.join(DATA, "fig5_summary.csv")
    with open(csv_path, "w", encoding="utf-8-sig") as f:
        f.write("method,t+1,t+3,t+5,t+1_hole,t+1_outside\n")
        for label, v, ins, outs in rows:
            f.write(f"{label},{v[0]:.4f},{v[1]:.4f},{v[2]:.4f},"
                    f"{ins[0]:.4f},{outs[0]:.4f}\n")
    print(f"\n[ok] 写出 {csv_path}")

    md = os.path.join(OUT, "fig5_summary.md")
    with open(md, "w", encoding="utf-8") as f:
        f.write("# Fig 5 数值汇总（69 窗，gtseq_test30 非 NaN 区，vfill 重训后）\n\n")
        f.write("| 方法 | t+1 | t+3 | t+5 | t+1 孔内 | t+1 孔外 |\n")
        f.write("| --- | --- | --- | --- | --- | --- |\n")
        for label, v, ins, outs in rows:
            f.write(f"| {label} | {v[0]:.4f} | {v[1]:.4f} | {v[2]:.4f} | "
                    f"{ins[0]:.4f} | {outs[0]:.4f} |\n")
    print(f"[ok] 写出 {md}")

    # 补全 npy 与表 4-X 的一致性
    print("\n--- 补全 npy 自检（mask ∩ valid）---")
    for fn in ("ours_joint_test30.npy", "ours_joint_vfill_test30.npy"):
        p = os.path.join(DATA, fn)
        if not os.path.exists(p):
            print(f"[skip] {fn}")
            continue
        c = np.load(p)
        g = np.load(os.path.join(DATA, "clean_test30.npy"))
        m = np.load(os.path.join(DATA, "mask_test30.npy")) > 0.5
        v = np.load(os.path.join(DATA, "valid_test30.npy")) > 0.5
        ev = m & v & np.isfinite(c) & np.isfinite(g)
        print(f"  {fn}: 孔内 MAE={np.abs(c-g)[ev].mean():.4f}  "
              f"n={int(ev.sum())}  形状={c.shape}")


if __name__ == "__main__":
    main()
