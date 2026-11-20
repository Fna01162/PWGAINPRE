"""核对 fill 口径的 5 步序列：与 gtseq 对齐 + 孔内/孔外 MAE。"""
import sys
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "compare"))

from common import cfg as ccfg
from common.data import build_windows

DATA = os.path.join(ROOT, "vis", "data")
STEPS = [1, 3, 5]
ccfg.PRED_STEPS = 5
tgt = int(ccfg.TARGET_FRAME)

gt = np.load(os.path.join(DATA, "gtseq_test30.npy"))
wins = build_windows("test", 0.30)
n = min(len(gt), len(wins))
holes = np.stack([wins[i]["art"][tgt] > 0.5 for i in range(n)])

print(f"{'文件':<44}{'t+1':>9}{'t+3':>9}{'t+5':>9}")
for name in ("predseq_ours_joint_test30_5step.npy",
             "predseq_ours_joint_test30_5step_fill.npy",
             "predseq_ours_joint_test30_5step_vfill.npy",
             "predseq_gain_test30_5step.npy"):
    p = os.path.join(DATA, name)
    if not os.path.exists(p):
        print(f"{name:<44}  [缺]")
        continue
    a = np.load(p)[:n]
    row = []
    for j in range(3):
        ok = np.isfinite(a[:, j]) & np.isfinite(gt[:n, j])
        row.append(np.abs(a[:, j] - gt[:n, j])[ok].mean())
    print(f"{name.replace('predseq_', '').replace('_test30_5step.npy', ''):<44}"
          f"{row[0]:>9.4f}{row[1]:>9.4f}{row[2]:>9.4f}")

print("\n孔内 / 孔外拆分（Ours fill vs gain）")
for name in ("predseq_ours_joint_test30_5step.npy",
             "predseq_ours_joint_test30_5step_fill.npy",
             "predseq_ours_joint_test30_5step_vfill.npy",
             "predseq_gain_test30_5step.npy"):
    p = os.path.join(DATA, name)
    if not os.path.exists(p):
        continue
    a = np.load(p)[:n]
    tag = name.replace("predseq_", "").replace("_test30_5step.npy", "").replace(".npy", "")
    for j, s in enumerate(STEPS):
        ok = np.isfinite(a[:, j]) & np.isfinite(gt[:n, j])
        d = np.abs(a[:, j] - gt[:n, j])
        print(f"  {tag:<22} t+{s}: 孔内 {d[ok & holes].mean():.4f}  "
              f"孔外 {d[ok & ~holes].mean():.4f}  全 {d[ok].mean():.4f}")
