# -*- coding: utf-8 -*-
"""诊断：G 对「未遮挡帧」的输出，和观测原值差多少？

背景：Ours 的预测器输入是 `vcomp`（G 对整窗 10 帧的重建），而基线的补全输入是
`win["x"]` 只把最后一帧的孔填掉、其余帧保持观测原值。如果 G 把未遮挡帧也改写了，
那 Ours 的预测器在吃"被重建过一遍"的历史场，基线吃的是原始观测——这是不对等的。

oracle 探针已经显示：把孔内换真值后，孔外预测误差从 1.155 掉到 0.563，说明孔内
的信息会经卷积扩散到全场。那么"未被遮挡帧是否被 G 改写"就是关键嫌疑。

只打印，不写文件。
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "compare")):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch                                                            # noqa: E402

from config import Config                                               # noqa: E402
from train import build_contextual_fusion, make_training_cue            # noqa: E402
from common import cfg as ccfg                                          # noqa: E402
from common.masks import window_seed, window_train_structural           # noqa: E402
from untils.data import SlidingWindowDataset, crop_to                   # noqa: E402
from model import UNetGenerator                                         # noqa: E402

N_WIN = 4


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

    ds = SlidingWindowDataset(cfg.test_npy, normalizer=norm, input_steps=cfg.input_steps,
                              pred_steps=5, phys_channels=cfg.phys_channels)
    ds.length = N_WIN
    tgt = int(ccfg.TARGET_FRAME)

    with torch.no_grad():
        for q, (hx, hm, hr, fx, fm, fr) in enumerate(
                torch.utils.data.DataLoader(ds, batch_size=N_WIN, shuffle=False)):
            hx, hm, hr = hx.to(device), hm.to(device), hr.to(device)
            art = torch.tensor(np.stack([
                window_train_structural((hm * hr)[b, 0].cpu().numpy(), 0.30,
                                        window_seed("test", 0.30, b), tgt)
                for b in range(hx.shape[0])]), device=device)
            art5 = art[:, None].repeat(1, cfg.phys_channels, 1, 1, 1)
            given = hm * (1 - art5)
            xin = hx.clone()
            xin[:, :, tgt:tgt + 1] = hx[:, :, tgt:tgt + 1] * given[:, :, tgt:tgt + 1]
            min_ = hm.clone()
            min_[:, :, tgt:tgt + 1] = given[:, :, tgt:tgt + 1]
            cue, em = make_training_cue(xin, min_, hr, hm, tgt)
            xb = build_contextual_fusion(xin, em, cue, torch.zeros_like(xin), 0.)
            vcomp = G(xb, em)[:, 0]                       # [B,Tin,H,W]

            h_np = crop_to(hx[:, 0]).cpu().numpy()
            v_np = crop_to(vcomp).cpu().numpy()
            m_np = crop_to(hm[:, 0]).cpu().numpy()
            obs = m_np > 0.5

            print(f"\n=== 前 {N_WIN} 窗：G 输出 vs 观测原值（观测区，归一化单位）===")
            print(f"{'帧':<5}{'RMS 差':>10}{'最大差':>10}{'相关系数':>12}")
            for t in range(hx.shape[2]):
                if t == tgt:
                    continue          # target 帧本来就打了孔，单独看
                d = (v_np[:, t] - h_np[:, t])[obs[:, t]]
                a, b = v_np[:, t][obs[:, t]], h_np[:, t][obs[:, t]]
                cc = float(np.corrcoef(a, b)[0, 1]) if a.size > 2 else np.nan
                print(f"t{t:<4}{np.sqrt((d**2).mean()):>10.5f}"
                      f"{np.abs(d).max():>10.5f}{cc:>12.4f}")
            # target 帧的孔内：完成值 vs 真值（用观测区外的孔内像素无法求真值，
            # 这里只报"孔内被 G 写成什么样"的量级）
            hole = crop_to(art)[:, tgt] > 0.5
            print(f"t{tgt:<4}（孔内）G 输出 RMS={np.sqrt((v_np[:, tgt][hole]**2).mean()):.5f}"
                  f"  孔外与观测的最大差={np.abs((v_np[:, tgt]-h_np[:, tgt])[~hole & obs[:, tgt]]).max():.5f}")


if __name__ == "__main__":
    main()
