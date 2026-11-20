# -*- coding: utf-8 -*-
"""Oracle 实验：把补全换成真值，看孔内预测误差最多能降多少。

问题：Ours 补全 MAE 0.5256 明显优于 gain 0.7195，为什么 5 步预测没有更好？
直觉是"补全好→预测也该好"。本探针把补全输入直接换成 **真值**（上界实验），
用同一个 P 前向，量出"补全完美"能把孔内预测 MAE 从多少降到多少。

如果连真值补全都降不下来，那说明预测误差由"未来帧本身的不可预测性"主导，
补全精度对预测的杠杆本来就只有这么点 —— 不是模型没用好补全。

只打印，不写文件。
"""
import os
import sys

import numpy as np                      # 必须在 torch 之前，避免 OMP #15

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "compare")):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch                                                            # noqa: E402

from config import Config                                               # noqa: E402
from common import cfg as ccfg                                          # noqa: E402
from common.data import build_windows, inverse_v                        # noqa: E402
from untils.data import SlidingWindowDataset, crop_to, pad_to           # noqa: E402
from predictor import WindFieldPredictor                                # noqa: E402

DATA = os.path.join(ROOT, "vis", "data")
STEPS = [1, 3, 5]


def main():
    ccfg.PRED_STEPS = 5
    cfg = Config(chain_mode="D")
    device = torch.device(cfg.device)
    ckpt_path = os.path.join(ROOT, "outputs_single_v",
                             "joint_pred_Tin10_Tout1_lp0.1_D", "joint_best.pth")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    norm = ckpt["normalizer"]

    P = WindFieldPredictor(cfg.phys_channels + 2, cfg.hidden_channels,
                           cfg.num_layers, 3, max(STEPS)).to(device)
    P.load_state_dict(ckpt["predictor"])
    P.eval()

    ds = SlidingWindowDataset(cfg.test_npy, normalizer=norm,
                              input_steps=cfg.input_steps, pred_steps=max(STEPS),
                              phys_channels=cfg.phys_channels)
    wins = build_windows("test", 0.30)                 # 提供归一化真值与结构楔
    n = min(len(ds), len(wins))
    ds.length = n
    loader = torch.utils.data.DataLoader(ds, batch_size=cfg.batch_size,
                                         shuffle=False, num_workers=0)
    tgt = int(ccfg.TARGET_FRAME)

    hole_l, orc_hole_l, out_l, orc_out_l = [], [], [], []
    win = 0
    with torch.no_grad():
        for hx, hm, hr, fx, fm, fr in loader:
            hx, hm, hr = hx.to(device), hm.to(device), hr.to(device)
            fx, fm, fr = fx.to(device), fm.to(device), fr.to(device)
            B = hx.shape[0]

            hole = np.stack([wins[win + b]["art"][tgt] > 0.5 for b in range(B)])
            hs = win
            win += B

            feats = hx[:, 1:cfg.phys_channels]
            hm1, hr1 = hm[:, 0:1], hr[:, 0:1]

            # 孔内换成归一化真值（其他帧本来就是观测，与实跑一致，不用动）
            clean_np = np.stack([wins[hs + b]["clean"][..., 0] for b in range(B)])
            clean = torch.tensor(np.stack([pad_to(clean_np[b]) for b in range(B)]),
                                 device=device)
            gt_in = hx[:, 0].clone()
            for b in range(B):
                # hole 是 85×125 的，先补到 91×128 再注入（crop 后不影响有效区）
                m = torch.tensor(pad_to(hole[b].astype(np.float32)) > 0.5,
                                 device=device)
                gt_in[b, tgt][m] = clean[b][tgt][m]

            pin = torch.cat([gt_in[:, None], feats, hm1, hr1], dim=1)   # [B,6,T,H,W]
            out_o = P(pin.permute(0, 2, 1, 3, 4).contiguous())          # [B,T,1,H,W]

            for j in STEPS:
                pr = inverse_v(crop_to(out_o[:, j - 1:j])[:, 0, 0].cpu().numpy())
                vv = crop_to((fm * fr)[:, 0:1, j - 1:j].permute(0, 2, 1, 3, 4))
                vv = vv[:, 0, 0].cpu().numpy()
                gt = inverse_v(crop_to(
                    fx[:, 0:1, j - 1:j].permute(0, 2, 1, 3, 4))[:, 0, 0].cpu().numpy())
                ok = (vv > 0.5) & np.isfinite(pr) & np.isfinite(gt)
                orc_hole_l.append(float(np.abs(pr - gt)[ok & hole].mean())
                                  if (ok & hole).any() else np.nan)
                orc_out_l.append(float(np.abs(pr - gt)[ok & ~hole].mean())
                                 if (ok & ~hole).any() else np.nan)

    print("\n=== oracle（补全=真值）孔内预测 ===")
    for j, s in enumerate(STEPS):
        print(f"  t+{s}: 孔内 MAE={orc_hole_l[j]:.4f}  孔外 MAE={orc_out_l[j]:.4f}")

    ref = os.path.join(DATA, "predseq_ours_joint_test30_5step.npy")
    gt_path = os.path.join(DATA, "gtseq_test30.npy")
    if not (os.path.exists(ref) and os.path.exists(gt_path)):
        print("\n[skip] 缺 predseq_ours_joint / gtseq，无法给出现行模型对照")
        return
    ours, gt = np.load(ref)[:n], np.load(gt_path)[:n]
    holes = np.stack([wins[i]["art"][tgt] > 0.5 for i in range(n)])
    print("\n=== 对照 ===")
    print(f"{'步':<5}{'实际(联合P)':>14}{'oracle补全':>14}{'可下降空间':>14}")
    for j, s in enumerate(STEPS):
        p, g = ours[:, j], gt[:, j]
        ok = np.isfinite(p) & np.isfinite(g) & holes
        a = np.abs(p - g)[ok].mean()
        o = orc_hole_l[j]
        print(f"t+{s:<4}{a:>14.4f}{o:>14.4f}{a - o:>14.4f}")
    print("\n注：oracle 的『孔外 MAE』应与实际模型的孔外 MAE 一致（输入在孔外本相同），"
          "不一致说明探针构造有误。")


if __name__ == "__main__":
    main()
