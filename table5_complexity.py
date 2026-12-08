# -*- coding: utf-8 -*-
"""论文表 5（5.6 模型复杂度与效率）：统一口径统计。

统一口径：
  - 样本 = 一个补全窗口（Tin=12 帧历史 -> 补全 12 帧 V；Ours 额外预测 Tout=36 帧）。
  - 参数量 = 推理阶段可训练参数（不含 PatchGAN 判别器 D）。
  - FLOPs = 单窗口推理浮点运算量（MACs x 2），B=1。
  - 逐帧方法（GAIN/CGAN/DSA-UNet）按单帧 x Tin；SAITS 按单 patch x N_patch。
  - 空间尺寸统一为 pad 后 91x128。
  - 推理延迟 = CPU 实测（bs=1，warmup 5 + repeat 50 取均值）。
  - 峰值内存 = CPU 实测 RSS 增量（GB），替代 GPU 显存（论文表 3 为纯 CPU 环境）。
"""
import os
import sys
import time
import gc
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn as nn
import thop
import psutil

from model import UNetGenerator
from predictor import WindFieldPredictor
from untils.refiner import ResidualRefiner
from compare.baselines.nn_models import SAITS, MemoryUNet, DSAUNet, NestedUNet
from compare.common import cfg

H, W = cfg.PAD_H, cfg.PAD_W                     # 91, 128
TIN = cfg.INPUT_STEPS                           # 12
TOUT = cfg.PRED_STEPS                           # 36
N_IN = cfg.PHYS_CHANNELS * cfg.PATCH * cfg.PATCH  # 1024

WARMUP = 5
REPEAT = 50
BENCH = False  # 是否实测推理延迟/峰值内存（--bench 开启，约 10 分钟）
torch.set_num_threads(16)


def n_patches():
    p, s = cfg.PATCH, cfg.PATCH_STRIDE
    rs = list(range(0, max(1, H - p + 1), s))
    if rs[-1] != H - p:
        rs.append(H - p)
    cs = list(range(0, max(1, W - p + 1), s))
    if cs[-1] != W - p:
        cs.append(W - p)
    return len(rs) * len(cs)


def params_m(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6


def _mha_macs(model, *inputs):
    """累计前向中所有 nn.MultiheadAttention 的 MACs（thop 不统计 MHA 内部线性层）。"""
    acc = [0]
    hooks = []

    def _make():
        def hook(module, args, kwargs):
            q = args[0]
            B, L, D = q.shape
            h = module.num_heads
            dh = D // h
            macs = 3 * B * L * D * D          # in_proj (q/k/v)
            macs += 2 * B * h * L * L * dh    # QK^T + attn@V
            macs += B * L * D * D             # out_proj
            acc[0] += macs
        return hook

    for m in model.modules():
        if isinstance(m, nn.MultiheadAttention):
            hooks.append(m.register_forward_hook(_make()))
    with torch.no_grad():
        model(*inputs)
    for hk in hooks:
        hk.remove()
    return acc[0]


def profile(name, model, inputs, repeat=1):
    """返回 (params_M, flops_G)。repeat 用于逐帧/逐 patch 方法的窗口累加。"""
    model.eval()
    macs, _ = thop.profile(model, inputs=inputs, verbose=False)
    extra = _mha_macs(model, *inputs)
    total_macs = macs + extra
    flops_g = total_macs * 2 / 1e9 * repeat
    pm = params_m(model)
    print(f"  {name:<22s} params={pm:9.3f}M  FLOPs={flops_g:9.4f}G")
    return pm, flops_g


def bench_latency(model, inputs, warmup=WARMUP, repeat=REPEAT):
    """CPU 实测单样本（最小推理单元）推理耗时，返回 ms。"""
    if not BENCH:
        return 0.0
    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            model(*inputs)
        t0 = time.perf_counter()
        for _ in range(repeat):
            model(*inputs)
        dt = (time.perf_counter() - t0) / repeat
    return dt * 1000.0


def bench_peak_mem(model, inputs, warmup=3, repeat=10):
    """CPU 实测前向推理峰值 RSS 增量（GB），近似 GPU 显存占用。"""
    if not BENCH:
        return 0.0
    model.eval()
    proc = psutil.Process()
    with torch.no_grad():
        for _ in range(warmup):
            model(*inputs)
        gc.collect()
        base = proc.memory_info().rss
        peak = base
        for _ in range(repeat):
            model(*inputs)
            peak = max(peak, proc.memory_info().rss)
    return (peak - base) / 1e9


def main():
    global BENCH
    ap = argparse.ArgumentParser(description="论文表5模型复杂度统计")
    ap.add_argument("--bench", action="store_true",
                    help="额外实测 CPU 推理延迟与峰值内存（约 10 分钟）")
    args = ap.parse_args()
    BENCH = args.bench

    print("=" * 76)
    print("论文表5：模型复杂度统计（B=1, 单样本=单窗口 Tin=%d）" % TIN)
    print("空间尺寸 %dx%d, patch=%d/%d -> %d patches/窗口"
          % (H, W, cfg.PATCH, cfg.PATCH_STRIDE, n_patches()))
    print("=" * 76)

    NP = n_patches()
    rows = []  # dict(method, params_M, flops_G, infer_ms_window, mem_GB)

    # 1) GAIN（逐帧）
    g = UNetGenerator(8, 1, 48, use_cue=False, use_nafblock=False,
                      use_volformer=False, use_axial_w=False)
    gain_in = (torch.randn(1, 4, 1, H, W), torch.randn(1, 4, 1, H, W))
    pm, fl = profile("GAIN (per frame)", g, gain_in)
    lat = bench_latency(g, gain_in) * TIN
    mem = bench_peak_mem(g, gain_in)
    rows.append(dict(method="GAIN", params_M=pm, flops_G=fl * TIN,
                     infer_ms=lat, mem_GB=mem))

    # 2) SAITS（逐 patch）
    saits = SAITS(n_v=cfg.PATCH * cfg.PATCH, n_in=N_IN)
    saits_in = (torch.randn(1, TIN, N_IN), torch.randn(1, TIN, N_IN))
    pm, fl = profile("SAITS (per patch)", saits, saits_in)
    lat = bench_latency(saits, saits_in) * NP
    mem = bench_peak_mem(saits, saits_in)
    rows.append(dict(method="SAITS", params_M=pm, flops_G=fl * NP,
                     infer_ms=lat, mem_GB=mem))

    # 3) HESS
    hess = MemoryUNet(base=16, in_channels=4, partial=True)
    hess_in = (torch.randn(1, TIN, 4, H, W), torch.randn(1, TIN, 1, H, W))
    pm, fl = profile("HESS", hess, hess_in)
    lat = bench_latency(hess, hess_in)
    mem = bench_peak_mem(hess, hess_in)
    rows.append(dict(method="HESS", params_M=pm, flops_G=fl,
                     infer_ms=lat, mem_GB=mem))

    # 4) BiConvLSTM-UNet
    biconv = MemoryUNet(base=16, in_channels=4, partial=False)
    biconv_in = (torch.randn(1, TIN, 4, H, W), torch.randn(1, TIN, 1, H, W))
    pm, fl = profile("BiConvLSTM-UNet", biconv, biconv_in)
    lat = bench_latency(biconv, biconv_in)
    mem = bench_peak_mem(biconv, biconv_in)
    rows.append(dict(method="BiConvLSTM-UNet", params_M=pm, flops_G=fl,
                     infer_ms=lat, mem_GB=mem))

    # 5) CGAN（逐帧）
    cgan = NestedUNet(4, 1, base=24)
    cgan_in = (torch.randn(1, 4, H, W), torch.randn(1, 1, H, W))
    pm, fl = profile("CGAN (per frame)", cgan, cgan_in)
    lat = bench_latency(cgan, cgan_in) * TIN
    mem = bench_peak_mem(cgan, cgan_in)
    rows.append(dict(method="CGAN", params_M=pm, flops_G=fl * TIN,
                     infer_ms=lat, mem_GB=mem))

    # 6) DSA-UNet（逐帧）
    dsa = DSAUNet(4, base=24)
    dsa_in = (torch.randn(1, 4, H, W), torch.randn(1, 1, H, W))
    pm, fl = profile("DSA-UNet (per frame)", dsa, dsa_in)
    lat = bench_latency(dsa, dsa_in) * TIN
    mem = bench_peak_mem(dsa, dsa_in)
    rows.append(dict(method="DSA-UNet", params_M=pm, flops_G=fl * TIN,
                     infer_ms=lat, mem_GB=mem))

    # 7) PWGAINPRE（Ours）：G + R + P
    G = UNetGenerator(cfg.PHYS_CHANNELS * 2, 1, cfg.OURS_BASE_FILTER,
                      use_cue=True, use_nafblock=True, use_axial_w=True,
                      axial_num_pairs=1, axial_num_heads=4)
    R = ResidualRefiner(in_channels=13, base_filter=16)
    P = WindFieldPredictor(1, cfg.HIDDEN_CHANNELS, 2, 3, TOUT)

    G_in = (torch.randn(1, 4, TIN, H, W), torch.randn(1, 4, TIN, H, W))
    R_in = (torch.randn(1, 13, 1, H, W),)
    P_in = (torch.randn(1, TIN, 1, H, W),)

    pm_g, fl_g = profile("Ours-G (UNet)", G, G_in)
    pm_r, fl_r = profile("Ours-R (Refiner)", R, R_in)
    pm_p, fl_p = profile("Ours-P (Predictor)", P, P_in)

    lat_g = bench_latency(G, G_in)
    lat_r = bench_latency(R, R_in) * TIN   # Refiner 逐帧
    lat_p = bench_latency(P, P_in)
    mem_g = bench_peak_mem(G, G_in)
    mem_r = bench_peak_mem(R, R_in)
    mem_p = bench_peak_mem(P, P_in)

    pm_ours = pm_g + pm_r + pm_p
    fl_ours = fl_g + fl_r + fl_p
    lat_ours = lat_g + lat_r + lat_p
    mem_ours = max(mem_g, mem_r, mem_p)
    print("  Ours total params=%.3fM  FLOPs=%.4fG  infer=%.1fms  peak_mem=%.3fGB"
          % (pm_ours, fl_ours, lat_ours, mem_ours))

    # Separate 与 Ours 推理结构相同（G+R+P），仅训练方式不同
    rows.append(dict(method="PWGAINPRE-Separate", params_M=pm_ours, flops_G=fl_ours,
                     infer_ms=lat_ours, mem_GB=mem_ours))
    rows.append(dict(method="PWGAINPRE (Ours)", params_M=pm_ours, flops_G=fl_ours,
                     infer_ms=lat_ours, mem_GB=mem_ours))

    # 训练时长：Ours 联合训练实测（batch=2, input=12 时 ~384s/epoch）。
    # 其余基线训练在服务器 GPU 进行，时长待服务器日志回填。
    train_time = {
        "PWGAINPRE (Ours)": 384.0,
    }

    print()
    print("=" * 76)
    print("%-20s %10s %11s %13s %13s %12s" %
          ("Method", "Params(M)", "FLOPs(G)", "Infer_ms", "TrainTime(s)", "PeakMem(GB)"))
    print("-" * 76)
    for r in rows:
        tt = train_time.get(r["method"], "")
        inf = "%.1f" % r["infer_ms"] if BENCH else ""
        mem = "%.3f" % r["mem_GB"] if BENCH else ""
        print("%-20s %10.3f %11.4f %13s %13s %12s"
              % (r["method"], r["params_M"], r["flops_G"], inf, tt, mem))

    # 写 CSV
    out_csv = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "table5_complexity_summary.csv")
    with open(out_csv, "w", encoding="utf-8") as f:
        f.write("Method,Params_M,GFLOPs,Infer_ms_per_window,Train_Time_s_per_epoch,Peak_Mem_GB\n")
        for r in rows:
            tt = train_time.get(r["method"], "")
            inf = "%.2f" % r["infer_ms"] if BENCH else ""
            mem = "%.4f" % r["mem_GB"] if BENCH else ""
            f.write("%s,%.4f,%.4f,%s,%s,%s\n"
                    % (r["method"], r["params_M"], r["flops_G"], inf, tt, mem))
    print()
    print("已写入: %s" % out_csv)


if __name__ == "__main__":
    main()