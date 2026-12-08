# -*- coding: utf-8 -*-
"""快速探针：测各模型 CPU 单次前向耗时，用于决定复杂度实测的 repeat 次数。"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from model import UNetGenerator
from predictor import WindFieldPredictor
from untils.refiner import ResidualRefiner
from compare.baselines.nn_models import SAITS, MemoryUNet, DSAUNet, NestedUNet
from compare.common import cfg

H, W = cfg.PAD_H, cfg.PAD_W
TIN = cfg.INPUT_STEPS
TOUT = cfg.PRED_STEPS
N_IN = cfg.PHYS_CHANNELS * cfg.PATCH * cfg.PATCH

torch.set_num_threads(16)


def bench(name, model, inputs, repeat=1):
    model.eval()
    with torch.no_grad():
        for _ in range(1):
            model(*inputs)
        t0 = time.perf_counter()
        for _ in range(repeat):
            model(*inputs)
        dt = time.perf_counter() - t0
    print(f"{name:<22s} {repeat}x = {dt:7.2f}s  (per={dt/repeat:.3f}s)")


if __name__ == "__main__":
    g = UNetGenerator(cfg.PHYS_CHANNELS * 2, 1, cfg.OURS_BASE_FILTER,
                      use_cue=True, use_nafblock=True, use_axial_w=True,
                      axial_num_pairs=1, axial_num_heads=4)
    bench("Ours-G (UNet)", g, (torch.randn(1, 4, TIN, H, W), torch.randn(1, 4, TIN, H, W)))

    p = WindFieldPredictor(1, cfg.HIDDEN_CHANNELS, 2, 3, TOUT)
    bench("Ours-P (Predictor)", p, (torch.randn(1, TIN, 1, H, W),))

    ga = UNetGenerator(8, 1, 48, use_cue=False, use_nafblock=False,
                       use_volformer=False, use_axial_w=False)
    bench("GAIN (per frame)", ga, (torch.randn(1, 4, 1, H, W), torch.randn(1, 4, 1, H, W)))

    hess = MemoryUNet(base=16, in_channels=4, partial=True)
    bench("HESS", hess, (torch.randn(1, TIN, 4, H, W), torch.randn(1, TIN, 1, H, W)))

    saits = SAITS(n_v=cfg.PATCH * cfg.PATCH, n_in=N_IN)
    bench("SAITS (per patch)", saits, (torch.randn(1, TIN, N_IN), torch.randn(1, TIN, N_IN)))

    cgan = NestedUNet(4, 1, base=24)
    bench("CGAN (per frame)", cgan, (torch.randn(1, 4, H, W), torch.randn(1, 1, H, W)))

    dsa = DSAUNet(4, base=24)
    bench("DSA-UNet (per frame)", dsa, (torch.randn(1, 4, H, W), torch.randn(1, 1, H, W)))