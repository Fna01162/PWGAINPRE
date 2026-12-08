# -*- coding: utf-8 -*-
"""论文表 5 统一复杂度与计算效率基准测试（Params / FLOPs / Latency / Peak VRAM）。

修复原脚本将 [B, Tin, C, H, W] 错传成 [B, C, Tin, H, W] 导致的崩溃，并覆盖：
  1. PWGAINPRE 在线推理全链路（G + R[PSWR] + P，不含仅训练期使用的判别器 D）及各子模块拆解；
  2. compare/baselines 全部深度学习基线（GAIN / BRITS / SAITS / HESS / BiConvLSTM-UNet / CGAN / DSA-UNet）。

用法（项目根目录，服务器 GPU）：
    python measure_complexity.py
    python measure_complexity.py --warmup 10 --iters 50 --out complexity_table5.csv
"""
import argparse
import csv
import os
import sys
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np  # noqa: F401
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
COMPARE_DIR = os.path.join(ROOT, "compare")
for _p in (ROOT, COMPARE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from config import Config
from model import UNetGenerator
from predictor import WindFieldPredictor
from untils.refiner import ResidualRefiner, apply_refiner
from untils.wavelet import wavelet_feature_channels


def count_params_m(modules):
    if not isinstance(modules, (list, tuple)):
        modules = [modules]
    return sum(p.numel() for m in modules if m is not None for p in m.parameters()) / 1e6


def estimate_flops_g(fn):
    """使用 PyTorch 2.x 内置 FlopCounterMode 统计单样本 FLOPs（G）；不可用时返回 NaN。"""
    try:
        from torch.utils.flop_counter import FlopCounterMode
        with FlopCounterMode(display=False) as fc:
            with torch.no_grad():
                fn()
        return fc.get_total_flops() / 1e9
    except Exception:
        return float("nan")


def benchmark_fn(fn, dev, warmup=5, iters=30):
    is_cuda = (dev.type == "cuda")
    if is_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
    with torch.no_grad():
        for _ in range(warmup):
            fn()
        if is_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        if is_cuda:
            torch.cuda.synchronize()
    latency_ms = (time.perf_counter() - t0) / max(iters, 1) * 1000.0
    vram_gb = (torch.cuda.max_memory_allocated(dev) / (1024 ** 3)) if is_cuda else 0.0
    return latency_ms, vram_gb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--out", default="complexity_table5.csv")
    args = ap.parse_args()

    cfg = Config()
    dev = torch.device(cfg.device)
    Tin = cfg.input_steps
    Tout = max(cfg.multi_step_predictions)
    H, W = 91, 128
    print(f"[Table 5 Benchmark] device={dev} | Tin={Tin}, Tout={Tout}, grid={H}x{W}")

    # 1. 构建 PWGAINPRE 核心模块（推理阶段不含判别器 D）
    G = UNetGenerator(
        cfg.phys_channels * 2, 1, cfg.base_filter,
        use_cue=cfg.use_cue, use_nafblock=cfg.use_nafblock, use_axial_w=cfg.use_axial_w
    ).to(dev).eval()
    wl_ch = wavelet_feature_channels(cfg.n_wavelet_levels) if cfg.use_wavelet else 0
    R = ResidualRefiner(in_channels=cfg.phys_channels + 5 + wl_ch,
                        base_filter=cfg.refiner_base_filter).to(dev).eval()
    P = WindFieldPredictor(1, cfg.hidden_channels, cfg.num_layers, 3, Tout).to(dev).eval()

    # 构造合规形状张量（修复 P0-3：P 输入必须是 [B, Tin, C, H, W]！）
    xb = torch.randn(1, cfg.phys_channels, Tin, H, W, device=dev)
    em = torch.ones(1, cfg.phys_channels, Tin, H, W, device=dev)
    given_1 = torch.ones(1, 1, H, W, device=dev)
    x_p = torch.randn(1, Tin, 1, H, W, device=dev)

    def run_G():
        return G(xb, em)

    def run_P():
        return P(x_p)

    def run_GR():
        v = G(xb, em)
        out = []
        for t in range(Tin):
            out.append(apply_refiner(R, v[:, :, t], xb[:, :, t:t + 1], given_1, given_1, given_1, cfg, dev))
        return torch.stack(out, dim=2)

    def run_GRP():
        v = run_GR()
        return P(v.permute(0, 2, 1, 3, 4).contiguous())

    rows = []

    def record(name, modules, fn):
        params_m = count_params_m(modules)
        flops_g = estimate_flops_g(fn)
        lat_ms, vram_gb = benchmark_fn(fn, dev, warmup=args.warmup, iters=args.iters)
        rows.append({
            "Method": name,
            "Params_M": round(params_m, 4),
            "FLOPs_G": "" if np.isnan(flops_g) else round(flops_g, 4),
            "Inference_Latency_ms": round(lat_ms, 3),
            "Peak_VRAM_GB": round(vram_gb, 4),
        })
        print(f"  {name:24s} | Params={params_m:7.3f}M | FLOPs={flops_g:8.2f}G | "
              f"Latency={lat_ms:8.2f} ms | VRAM={vram_gb:.3f} GB")

    record("PWGAINPRE-G (3D UNet)", G, run_G)
    record("PWGAINPRE-P (ConvLSTM)", P, run_P)
    record("PWGAINPRE-Impute (G+R)", [G, R], run_GR)
    record("PWGAINPRE-Full (G+R+P)", [G, R, P], run_GRP)

    # 2. 对比基线（补全网络本体，单样本窗口推理口径）
    try:
        from baselines import nn_models, gain as gain_bl
        from common import cfg as ccfg

        n_v = ccfg.PATCH ** 2
        n_in = ccfg.PHYS_CHANNELS * n_v
        x_patch = torch.randn(1, Tin, n_in, device=dev)
        m_patch = torch.ones(1, Tin, n_in, device=dev)
        d_patch = torch.zeros(1, Tin, n_in, device=dev)
        x_grid = torch.randn(1, Tin, ccfg.PHYS_CHANNELS, H, W, device=dev)
        m_grid = torch.ones(1, Tin, 1, H, W, device=dev)
        x_fr = torch.randn(Tin, ccfg.PHYS_CHANNELS, H, W, device=dev)
        m_fr = torch.ones(Tin, 1, H, W, device=dev)
        x_g1 = torch.randn(Tin, ccfg.PHYS_CHANNELS, 1, H, W, device=dev)
        m_g1 = torch.ones(Tin, ccfg.PHYS_CHANNELS, 1, H, W, device=dev)

        m_gain = gain_bl.build_g().to(dev).eval()
        record("GAIN", m_gain, lambda: m_gain(x_g1, m_g1))

        m_brits = nn_models.BRITS(n_v, n_in, 64).to(dev).eval()
        record("BRITS (1-patch)", m_brits, lambda: m_brits(x_patch, m_patch, d_patch))

        m_saits = nn_models.SAITS(n_v, n_in).to(dev).eval()
        record("SAITS (1-patch)", m_saits, lambda: m_saits(x_patch, m_patch, d_patch))

        m_hess = nn_models.MemoryUNet(base=16, partial=True).to(dev).eval()
        record("HESS", m_hess, lambda: m_hess(x_grid, m_grid))

        m_bi = nn_models.MemoryUNet(base=16, partial=False).to(dev).eval()
        record("BiConvLSTM-UNet", m_bi, lambda: m_bi(x_grid, m_grid))

        m_cgan = nn_models.NestedUNet().to(dev).eval()
        record("CGAN", m_cgan, lambda: m_cgan(x_fr, m_fr))

        m_dsa = nn_models.DSAUNet().to(dev).eval()
        record("DSA-UNet", m_dsa, lambda: m_dsa(x_fr, m_fr))
    except Exception as e:
        print(f"[warn] 对比基线测量跳过：{e}")

    with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n✅ Saved Table 5 complexity benchmark to: {args.out}")


if __name__ == "__main__":
    main()
