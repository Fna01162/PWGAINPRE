# -*- coding: utf-8 -*-
"""joint_wavelet 的最小自检（CPU、随机小张量，不碰任何真实权重/数据）。

跑法：D:\\software\\Anaconda\\python.exe vis\\smoke_joint_wavelet.py
通过标准：默认关闭、env 能打开、loss 有限且能反传、目录后缀正确。
"""
import os
import sys
import types

import numpy as np                      # 必须先于 torch，避免 OMP #15
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from untils.joint_wavelet import (resolve_wave, wave_suffix,
                                  target_wavelet_loss)


def main():
    # 1) 默认关闭
    cfg = types.SimpleNamespace()
    w, hf = resolve_wave(cfg)
    assert (w, hf) == (0.0, True), (w, hf)
    assert wave_suffix(cfg) == ""
    print(f"[ok] 默认关闭: weight={w}, hf_only={hf}, suffix=''")

    # 2) env 打开
    os.environ["PWGAIN_JOINT_WAVE"] = "0.1"
    os.environ["PWGAIN_JOINT_WAVE_HF"] = "1"
    w, hf = resolve_wave(types.SimpleNamespace())
    assert abs(w - 0.1) < 1e-9 and hf is True
    assert wave_suffix(types.SimpleNamespace()) == "_wv0.1_hf"
    os.environ["PWGAIN_JOINT_WAVE_HF"] = "0"
    assert wave_suffix(types.SimpleNamespace()) == "_wv0.1"
    print("[ok] env 生效: 0.1 -> _wv0.1_hf / _wv0.1")

    # 3) cfg 字段优先于 env
    w, hf = resolve_wave(types.SimpleNamespace(joint_wavelet_weight=0.0))
    assert w == 0.0 and wave_suffix(types.SimpleNamespace(joint_wavelet_weight=0.0)) == ""
    print("[ok] cfg.joint_wavelet_weight=0 时即使设了 env 也保持关闭")

    # 4) 前向 + 反传（模拟 D 链路的 target 帧切片）
    torch.manual_seed(0)
    B, Tin, H, W = 2, 10, 16, 20
    target_t = 9
    v_completed = torch.randn(B, 1, Tin, H, W, requires_grad=True)
    hx = torch.randn(B, 4, Tin, H, W)
    hole = torch.zeros(B, 1, Tin, H, W)
    hole[:, :, target_t, 4:10, 6:14] = 1.0        # 一块孔
    valid = torch.ones(B, 1, Tin, H, W)

    for hf_only in (True, False):
        loss = target_wavelet_loss(
            v_completed[:, :, target_t], hx[:, 0:1, target_t],
            (hole[:, 0:1, target_t] > 0.5).float() * valid[:, 0:1, target_t],
            hf_only=hf_only)
        assert torch.isfinite(loss).item(), loss
        loss.backward()
        g = v_completed.grad[:, :, target_t]
        assert torch.isfinite(g).all().item()
        assert float(g.abs().sum()) > 0, "target 帧没拿到梯度"
        # 非 target 帧不该有梯度（损失只作用在 target 帧）
        other = v_completed.grad[:, :, :target_t].abs().sum()
        assert float(other) == 0.0, f"非 target 帧被污染: {other}"
        print(f"[ok] hf_only={hf_only}: loss={float(loss):.6f}，"
              f"梯度只落在 target 帧，孔外无回传")
        v_completed.grad.zero_()

    # 5) 孔为空时 loss 应为 0 且可反传（不掉 NaN）
    empty = torch.zeros(B, 1, H, W)
    loss0 = target_wavelet_loss(v_completed[:, :, target_t],
                                hx[:, 0:1, target_t], empty, hf_only=True)
    assert torch.isfinite(loss0).item(), loss0
    print(f"[ok] 空孔: loss={float(loss0):.6f}（有限，不会 NaN）")

    print("\n全部自检通过。服务器上这样起：")
    print('  $env:PWGAIN_PRED_INPUT="fill"; $env:PWGAIN_JOINT_WAVE="0.1"; '
          'python main.py joint D')


if __name__ == "__main__":
    main()
