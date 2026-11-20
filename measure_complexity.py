# -*- coding: utf-8 -*-
"""复杂度测量：G/P 参数量 + P 自回归推理时延 + P 峰值显存。

用法（在项目根目录，服务器 GPU）：
    python measure_complexity.py
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import time

import numpy as np  # noqa: F401  （先 numpy 后 torch，避免 Windows OMP 坑）
import torch

from config import Config
from model import UNetGenerator
from predictor import WindFieldPredictor


def nparam(m):
    return sum(p.numel() for p in m.parameters())


def main():
    cfg = Config()
    dev = torch.device(cfg.device)
    print("device:", dev)

    G = UNetGenerator(cfg.phys_channels * 2, 1, cfg.base_filter,
                      use_cue=True, use_nafblock=True, use_axial_w=True).to(dev)
    # predictor 只用风速通道 V，自回归 pred_steps=max(multi_step_predictions) 帧
    P = WindFieldPredictor(1, cfg.hidden_channels, cfg.num_layers, 3,
                           max(cfg.multi_step_predictions)).to(dev)

    print("G params", nparam(G))
    print("P params", nparam(P))

    x = torch.randn(1, 1, cfg.input_steps, 91, 128, device=dev)
    is_cuda = dev.type == "cuda"
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(dev)

    with torch.no_grad():
        for _ in range(5):
            P(x)
        if is_cuda:
            torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(50):
            P(x)
        if is_cuda:
            torch.cuda.synchronize()

    ms = (time.time() - t0) / 50 * 1000
    print(f"P 自回归推理（{cfg.pred_steps} 帧）ms: {ms:.2f}")
    if is_cuda:
        print("P 峰值显存 MB:", torch.cuda.max_memory_allocated(dev) / 1e6)


if __name__ == "__main__":
    main()
