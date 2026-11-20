# -*- coding: utf-8 -*-
"""把 Ours 的 5 步预测误差拆成「孔内 / 孔外」，并给出同一像素集上的基线对照位。

孔内 = 该窗口结构楔（只遮输入最后一帧）覆盖到的方位列，且落在 GT 有效区；
孔外 = GT 有效区的其余像素。补全方法之间的差别只存在于孔内，预测 MAE 却是在
全部有效区上平均的，所以拆开看才知道补全质量到底有没有传导到预测。
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "compare")):
    if p not in sys.path:
        sys.path.insert(0, p)

from common import cfg as ccfg                      # noqa: E402
from common.data import build_windows               # noqa: E402

DATA = os.path.join(ROOT, "vis", "data")
STEPS = [1, 3, 5]


def holes(rate=0.30):
    """每个窗口的孔内像素 [N,H,W]（结构楔只遮输入最后一帧，即 target 帧）。"""
    wins = build_windows("test", rate)
    tgt = int(ccfg.TARGET_FRAME)
    return np.stack([w["art"][tgt] > 0.5 for w in wins])


def report(name, pred, gt, hole):
    print(f"\n=== {name} ===")
    print(f"{'步':<4}{'孔内 MAE':>10}{'孔外 MAE':>10}{'全有效区':>10}"
          f"{'孔内占比':>10}{'孔内贡献':>10}")
    for j, s in enumerate(STEPS):
        p, g = pred[:, j], gt[:, j]
        ok = np.isfinite(p) & np.isfinite(g)
        din = ok & hole
        dout = ok & ~hole
        if din.sum() == 0:
            continue
        a_in = np.abs(p - g)[din].mean()
        a_out = np.abs(p - g)[dout].mean()
        a_all = np.abs(p - g)[ok].mean()
        ratio = din.sum() / ok.sum()
        # 孔内占总误差的份额（按像素数加权）
        share = a_in * din.sum() / (a_all * ok.sum())
        print(f"t+{s:<3}{a_in:>10.4f}{a_out:>10.4f}{a_all:>10.4f}"
              f"{ratio*100:>9.1f}%{share*100:>9.1f}%")


def main():
    # compare/common/cfg.py 默认 PRED_STEPS=1（73 窗），Fig 5 是 5 步（69 窗），必须先改
    ccfg.PRED_STEPS = 5
    gt = np.load(os.path.join(DATA, "gtseq_test30.npy"))
    hole = holes()
    print(f"孔内像素占有效区 {hole[np.isfinite(gt[:, 0])].mean()*100:.1f}%")
    n = min(len(hole), gt.shape[0])
    hole, gt = hole[:n], gt[:n]

    cands = [("Ours 联合训练", "predseq_ours_joint_test30_5step.npy"),
             ("gain（5 步专用 P）", "predseq_gain_test30_5step.npy")]
    for name, fn in cands:
        path = os.path.join(DATA, fn)
        if not os.path.exists(path):
            print(f"\n[skip] {name}: 缺 {fn}")
            continue
        report(name, np.load(path)[:n], gt, hole)


if __name__ == "__main__":
    main()
