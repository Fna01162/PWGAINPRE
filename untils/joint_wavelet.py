# -*- coding: utf-8 -*-
"""联合训练（train_joint.py）的小波高频损失开关 —— 默认关闭。

为什么要有这个模块
------------------
小波损失早就存在于 `untils/wavelet.py`，但只在**预训练**（train.py:140，
`lambda_wavelet=0.5`）进入总损失；`train_joint.py` 的联合总损失原来只有
recon + adv + tv + lambda_pred*pred，没有任何一项奖励高频，TV 项还在压高频。
实测表现：vfill 重训后 MAE 明显下降，而 W-HFF（0.6013→0.6019）、
方位向 PSD 能量比（0.0023→0.0024）、洞内一阶差分 RMS（0.354→0.354）全部原地不动。

本模块把已有的 wavelet 损失接进联合阶段，只作用在 **target 帧的人工孔内**，
与预训练的口径一致。

用法（服务器，项目根）
----------------------
```powershell
$env:PWGAIN_PRED_INPUT = "fill"     # 沿用只填孔口径
$env:PWGAIN_JOINT_WAVE = "0.1"      # 高频损失权重，0 = 关闭（默认）
$env:PWGAIN_JOINT_WAVE_HF = "1"     # 1 = 只约束 LH/HL/HH 高频子带（默认）；0 = 四子带等权
python main.py joint D
```

开启后输出目录自动追加 `_wv{weight}_hf`（或 `_wv{weight}`），例如
`joint_pred_Tin10_Tout1_lp0.1_D_vfill_wv0.1_hf`，**绝不覆盖 vfill 已训好的权重**。
两个字段会写进 cfg 并随 checkpoint 保存，便于复现。

验收指标（不要只看 MAE）
------------------------
- `vis/probe_detail_loss.py --ours ours_joint_vfill_test30` 的洞内差分 RMS
  （vfill 基线：方位 0.354 / 距离 0.202 / 边界台阶 0.604，GT 0.694/0.414/1.173）；
- 表 4-X 的 W-HFF、`vis/psd.py` 的能量比；
- 同时盯 MAE：高频项与 L1 有张力，MAE 略升 0.01~0.02 属正常，涨多了就降权重。
"""
import os

import torch  # noqa: F401  （保持与 untils 其它模块一致的导入习惯）

from untils.wavelet import wavelet_loss, wavelet_gradient_loss


def resolve_wave(cfg=None):
    """返回 (weight, hf_only)。cfg 字段优先，其次环境变量，默认 (0.0, True)。"""
    w = getattr(cfg, "joint_wavelet_weight", None)
    if w is None or str(w).strip() == "":
        w = os.environ.get("PWGAIN_JOINT_WAVE", "0")
    try:
        w = float(w)
    except (TypeError, ValueError):
        raise ValueError(f"joint_wavelet_weight 必须是非负数，收到 {w!r}")
    if w < 0:
        raise ValueError(f"joint_wavelet_weight 必须是非负数，收到 {w}")

    hf = getattr(cfg, "joint_wavelet_hf_only", None)
    if hf is None or str(hf).strip() == "":
        hf = os.environ.get("PWGAIN_JOINT_WAVE_HF", "1")
    if isinstance(hf, str):
        hf = hf.strip().lower() not in ("0", "false", "no", "off")
    else:
        hf = bool(hf)
    return w, hf


def wave_suffix(cfg=None):
    """输出目录后缀；weight=0 时为空串（不改变任何现有行为）。"""
    w, hf = resolve_wave(cfg)
    if w <= 0:
        return ""
    return f"_wv{w:g}" + ("_hf" if hf else "")


def isolate_output_dir(cfg):
    """开启高频损失时隔离输出目录，防止覆盖 vfill 权重。只在训练端调用。"""
    suffix = wave_suffix(cfg)
    if not suffix or suffix in os.path.basename(str(cfg.output_dir)):
        return False
    old = cfg.output_dir
    cfg.output_dir = str(cfg.output_dir).rstrip("\\/") + suffix
    cfg.model_path = os.path.join(cfg.output_dir, "joint_best.pth")
    os.makedirs(cfg.output_dir, exist_ok=True)
    print(f"[cfg] 联合小波高频损失开启，输出目录隔离：\n"
          f"      {old}\n   -> {cfg.output_dir}")
    return True


def target_wavelet_loss(v_pred_t, v_true_t, hole_t, hf_only=True):
    """target 帧孔内的小波损失。

    Args:
        v_pred_t / v_true_t: [B, 1, H, W]，归一化 V（与 recon_loss 同一批张量）
        hole_t:              [B, 1, H, W]，人工孔 ∩ 有效区，1 = 参与统计
        hf_only:             True → wavelet_gradient_loss（只 LH/HL/HH）；
                             False → wavelet_loss（四子带等权，同预训练口径）
    """
    if hf_only:
        return wavelet_gradient_loss(v_pred_t, v_true_t, hole_t)
    return wavelet_loss(v_pred_t, v_true_t, missing_mask=hole_t)
