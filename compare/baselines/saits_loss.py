# -*- coding: utf-8 -*-
"""SAITS 三路联合损失（插补 / 重建 / 最终输出）。

从 nn_trainer.train_patch 的训练分支抽出，便于单元测试与复用。
"""
import torch


def saits_joint_loss(v_pred, imp, rec, x, m, clean, art, n_v):
    """返回 (total, loss_imp, loss_rec)。

    掩码约定（见 data.py 的窗口定义）：
        valid : 真实有效区域（obs & rel），非全图
        art   : 人为结构遮挡（只落在 target 帧，真值已知）
        m     = valid * (1 - art) → 真观测且未被人为遮挡
    因此 m 天然排除了"无真值区域"（valid=0），重建损失只在有真值处监督。
    """
    tv_v = clean[..., :n_v]
    art_v = art[..., :n_v] if art.shape[-1] >= n_v else art
    rec_mask = m[..., :n_v]

    loss_imp = ((imp - tv_v) ** 2 * art_v).sum() / art_v.sum().clamp_min(1.0)
    loss_rec = ((rec - tv_v) ** 2 * rec_mask).sum() / rec_mask.sum().clamp_min(1.0)
    loss_out = ((v_pred - tv_v) ** 2 * art_v).sum() / art_v.sum().clamp_min(1.0)
    total = loss_imp + loss_rec + loss_out
    return total, loss_imp, loss_rec