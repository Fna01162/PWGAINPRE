# -*- coding: utf-8 -*-
"""三种预测器输入下的 5 步预测误差对照（同一个 P，只换输入）。

A. 实跑口径：P 吃 G 对整窗 10 帧的重建（`vcomp`）—— 现在 predseq_ours_joint 用的就是它
B. 修正常见口径：历史 9 帧保持**原始观测**，只有 target 帧的孔内用 G 补全填
   （这正是基线的做法：`comp4 = win["x"]; comp4[...,0] = comp_v`）
C. oracle：历史 9 帧原始观测 + target 帧孔内直接给真值（上界）

`probe_g_identity.py` 已确认 G 把未遮挡帧改写了（RMS 差 0.21~0.40、相关系数 0.80~0.95），
所以 A 与 B 的差别不在补全质量，而在"历史场是否被重建污染"。

只打印，不写文件。跑完 69 窗约数分钟（G 前向是主要开销）。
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
from train import build_contextual_fusion, make_training_cue            # noqa: E402
from common import cfg as ccfg                                          # noqa: E402
from common.masks import window_seed, window_train_structural           # noqa: E402
from common.data import build_windows, inverse_v                        # noqa: E402
from untils.data import SlidingWindowDataset, crop_to, pad_to           # noqa: E402
from untils.refiner import apply_refiner                                # noqa: E402
from model import UNetGenerator                                         # noqa: E402
from predictor import WindFieldPredictor                                # noqa: E402
from test_joint import build_refiner_from_checkpoint                    # noqa: E402

DATA = os.path.join(ROOT, "vis", "data")
STEPS = [1, 3, 5]


def main():
    ccfg.PRED_STEPS = 5
    cfg = Config(chain_mode="D")
    device = torch.device(cfg.device)
    ckpt = torch.load(os.path.join(ROOT, "outputs_single_v",
                                   "joint_pred_Tin10_Tout1_lp0.1_D", "joint_best.pth"),
                      map_location=device, weights_only=False)
    norm = ckpt["normalizer"]
    G = UNetGenerator(cfg.phys_channels * 2, 1, cfg.base_filter,
                      use_cue=True, use_nafblock=True, use_axial_w=True).to(device)
    G.load_state_dict(ckpt["model"])
    G.eval()
    R, _, _ = build_refiner_from_checkpoint(ckpt, cfg, device)
    P = WindFieldPredictor(cfg.phys_channels + 2, cfg.hidden_channels,
                           cfg.num_layers, 3, max(STEPS)).to(device)
    P.load_state_dict(ckpt["predictor"])
    P.eval()

    ds = SlidingWindowDataset(cfg.test_npy, normalizer=norm, input_steps=cfg.input_steps,
                              pred_steps=max(STEPS), phys_channels=cfg.phys_channels)
    wins = build_windows("test", 0.30)
    n = min(len(ds), len(wins))
    ds.length = n
    tgt = int(ccfg.TARGET_FRAME)
    loader = torch.utils.data.DataLoader(ds, batch_size=cfg.batch_size,
                                         shuffle=False, num_workers=0)

    acc = {k: {s: {"in": [], "out": []} for s in STEPS} for k in "AB"}
    win = 0
    with torch.no_grad():
        for hx, hm, hr, fx, fm, fr in loader:
            hx, hm, hr = hx.to(device), hm.to(device), hr.to(device)
            fx, fm, fr = fx.to(device), fm.to(device), fr.to(device)
            B = hx.shape[0]
            art = torch.tensor(np.stack([
                window_train_structural((hm * hr)[b, 0].cpu().numpy(), 0.30,
                                        window_seed("test", 0.30, win + b), tgt)
                for b in range(B)]), device=device)
            win += B
            art5 = art[:, None].repeat(1, cfg.phys_channels, 1, 1, 1)
            given = hm * (1 - art5)
            xin = hx.clone()
            xin[:, :, tgt:tgt + 1] = hx[:, :, tgt:tgt + 1] * given[:, :, tgt:tgt + 1]
            min_ = hm.clone()
            min_[:, :, tgt:tgt + 1] = given[:, :, tgt:tgt + 1]
            cue, em = make_training_cue(xin, min_, hr, hm, tgt)
            xb = build_contextual_fusion(xin, em, cue, torch.zeros_like(xin), 0.)
            vcomp = G(xb, em)
            if R is not None:
                vcomp[:, :, tgt:tgt + 1] = apply_refiner(
                    R, vcomp[:, :, tgt], hx[:, :, tgt:tgt + 1],
                    hm[:, :, tgt], hr[:, :, tgt], (hm * hr)[:, :, tgt],
                    cfg, device).unsqueeze(2)

            feats = hx[:, 1:cfg.phys_channels]
            inputs = {"A": vcomp[:, 0]}
            vB = hx[:, 0].clone()
            for b in range(B):
                # 注意 art 是 [Tin,H,W]，只有 target 帧有孔
                m = torch.tensor(pad_to(art[b, tgt].cpu().numpy().astype(np.float32)) > 0.5,
                                 device=device) & (hm[b, 0, tgt] > 0.5)
                vB[b, tgt] = torch.where(m, vcomp[b, 0, tgt], vB[b, tgt])
            inputs["B"] = vB

            hole = np.stack([wins[win - B + b]["art"][tgt] > 0.5 for b in range(B)])
            for k, v0 in inputs.items():
                pin = torch.cat([v0[:, None], feats, hm[:, 0:1], hr[:, 0:1]], dim=1)
                out = P(pin.permute(0, 2, 1, 3, 4).contiguous())
                for j in STEPS:
                    pr = inverse_v(crop_to(out[:, j - 1:j])[:, 0, 0].cpu().numpy())
                    vv = crop_to((fm * fr)[:, 0:1, j - 1:j].permute(0, 2, 1, 3, 4))
                    vv = vv[:, 0, 0].cpu().numpy()
                    gt = inverse_v(crop_to(
                        fx[:, 0:1, j - 1:j].permute(0, 2, 1, 3, 4))[:, 0, 0].cpu().numpy())
                    ok = (vv > 0.5) & np.isfinite(pr) & np.isfinite(gt)
                    acc[k][j]["in"].append(np.abs(pr - gt)[ok & hole])
                    acc[k][j]["out"].append(np.abs(pr - gt)[ok & ~hole])

    ref = os.path.join(DATA, "predseq_ours_joint_test30_5step.npy")
    gt = np.load(os.path.join(DATA, "gtseq_test30.npy"))[:n]
    ours = np.load(ref)[:n]
    holes = np.stack([wins[i]["art"][tgt] > 0.5 for i in range(n)])

    print(f"\n{'步':<5}{'A 孔内':>10}{'A 孔外':>10}{'A 全':>9}"
          f"{'B 孔内':>10}{'B 孔外':>10}{'B 全':>9}")
    for s in STEPS:
        a_in = np.concatenate(acc["A"][s]["in"]).mean()
        a_out = np.concatenate(acc["A"][s]["out"]).mean()
        b_in = np.concatenate(acc["B"][s]["in"]).mean()
        b_out = np.concatenate(acc["B"][s]["out"]).mean()
        p, g = ours[:, s - 1], gt[:, s - 1]
        ok = np.isfinite(p) & np.isfinite(g)
        a_all = np.abs(p - g)[ok].mean()
        # B 的全场按同样像素权重折算
        b_all = (b_in * (ok & holes).sum() + b_out * (ok & ~holes).sum()) / ok.sum()
        print(f"t+{s:<4}{a_in:>10.4f}{a_out:>10.4f}{a_all:>9.4f}"
              f"{b_in:>10.4f}{b_out:>10.4f}{b_all:>9.4f}")

    print("\nA = G 重建整窗（现有 predseq 口径）；B = 历史帧用原始观测、只填孔")


if __name__ == "__main__":
    main()
