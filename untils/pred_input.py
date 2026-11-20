# -*- coding: utf-8 -*-
"""预测器（WindFieldPredictor）输入 V 序列的组装口径 —— 全仓唯一实现。

为什么要有这个模块
------------------
补全网络 G 只在 target 帧（第 9 帧）被监督重建，其余 9 帧的输出没有任何约束，
实测与观测原值的相关系数只有 0.80~0.95、RMS 差 0.21~0.40（见 vis/probe_g_identity.py）。
如果直接把 G 的整窗输出当预测器输入，等于把**未缺失的历史帧也换成重建结果**：
既丢了观测信息，也和基线不对等（基线 `completed_v` 只把最后一帧的孔填掉、
其余帧保持观测原值，见 compare/baselines/api.py）。

实测影响（同一个已训好的 P，只换输入，vis/probe_pred_input.py）：
    t+1 整体 MAE 1.1611 -> 1.1150（-4.0%）
    t+3 整体 MAE 1.2479 -> 1.2039（-3.5%）

两种口径
--------
"recon"（默认，现有全部权重的训练口径）
    G 对整窗 10 帧的输出直接进预测器。
"fill"
    只把人工缺失（孔）位置换成补全值，其余位置保持观测原值。

由 cfg.pred_input_mode 选择；cfg 缺该字段时退回环境变量 PWGAIN_PRED_INPUT。
训练时请把 cfg.pred_input_mode 落进 checkpoint（train_joint.main 会写），
推理时从 ckpt 内嵌 cfg 恢复，保证历史结果可复现。
"""
import os

import torch

_MODE = os.environ.get("PWGAIN_PRED_INPUT", "recon").strip().lower()
_VALID = ("recon", "fill")


def resolve_mode(cfg=None):
    """决定本次运行用哪种口径：cfg 字段优先，其次环境变量，默认 "recon"。"""
    mode = getattr(cfg, "pred_input_mode", None)
    if mode is None or str(mode).strip() == "":
        mode = _MODE
    mode = str(mode).strip().lower()
    if mode not in _VALID:
        raise ValueError(
            "pred_input_mode 只能是 'recon' 或 'fill'，收到 %r"
            "（来源：cfg.pred_input_mode / 环境变量 PWGAIN_PRED_INPUT）" % (mode,))
    return mode


def adopt_ckpt_mode(cfg, ckpt):
    """推理端从 checkpoint 内嵌 cfg 恢复口径（旧 ckpt 没该字段 → 保持原行为 recon）。

    必须在 torch.load 之后调用；不然 fill 口径的权重会被当成 recon 用，
    或者 eval 脚本去装了旧权重的目录里取模型。
    """
    inner = ckpt.get("cfg") if isinstance(ckpt, dict) else None
    mode = None
    if isinstance(inner, dict):
        mode = inner.get("pred_input_mode")
    elif inner is not None:
        mode = getattr(inner, "pred_input_mode", None)
    if mode:
        cfg.pred_input_mode = str(mode).strip().lower()
    return resolve_mode(cfg)


def resolve_ckpt_dir(cfg):
    """定位该口径的训练产物目录（只算路径，不创建）。

    fill 口径的权重在 `<output_dir>_vfill` 下；recon 口径就在 `<output_dir>`。
    eval / 导出脚本必须用它算默认 ckpt 路径，否则 fill 模式下会静默加载旧的
    recon 权重，数字退回 1.1611 却看不出原因。
    """
    d = str(cfg.output_dir).rstrip("\\/")
    if resolve_mode(cfg) == "fill" and "_vfill" not in os.path.basename(d):
        return d + "_vfill"
    return d


def isolate_output_dir(cfg):
    """fill 口径必须写进独立目录，绝不覆盖 recon 口径训好的最佳权重。

    只在训练端调用；eval 端读 ckpt 内嵌 cfg，不需要也不该改目录。
    """
    if resolve_mode(cfg) != "fill":
        return False
    if "_vfill" in os.path.basename(str(cfg.output_dir)):
        return False
    old = cfg.output_dir
    cfg.output_dir = str(cfg.output_dir).rstrip("\\/") + "_vfill"
    cfg.model_path = os.path.join(cfg.output_dir, "joint_best.pth")
    os.makedirs(cfg.output_dir, exist_ok=True)
    print(f"[cfg] 预测器输入口径 = fill，输出目录隔离：\n"
          f"      {old}\n   -> {cfg.output_dir}")
    return True


def select_pred_v_series(v_completed, observed_x, art_mask, mode="recon"):
    """把补全结果整理成喂给预测器的 V 时间序列。

    Args:
        v_completed: [B, 1, Tin, H, W]  整窗补全输出（G / 插值 / 原值）
        observed_x:  [B, C, Tin, H, W]  归一化观测，通道 0 为 V（孔内是真值）
        art_mask:    [B, 1, Tin, H, W] 或 [B, Tin, H, W]  人工缺失掩码，1 = 被挖掉
        mode:        "recon" | "fill"

    Returns:
        [B, 1, Tin, H, W]
    """
    if str(mode).strip().lower() != "fill":
        return v_completed
    hole = art_mask
    if hole.dim() == 4:
        hole = hole.unsqueeze(1)
    hole = hole[:, 0:1] > 0.5
    return torch.where(hole, v_completed, observed_x[:, 0:1])
