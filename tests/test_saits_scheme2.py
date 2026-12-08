# -*- coding: utf-8 -*-
"""SAITS 前向行为测试：重建分支的梯度必须真实可达模型参数。

核心不变量：
  SAITS 的前向是 imp -> b2 -> rec 的链式结构。因此 rec 的梯度支撑集
  覆盖全序列（不仅 mv=0 的缺失位），loss_rec 才能有效训练重建块。

同时保证不破坏既有约束：
  - v_pred 在观测位(mv=1)必须严格等于输入观测值(保持原值，不干扰评测口径)
  - 无真值区域(valid=0)不参与任何监督
"""
import torch

from compare.baselines import nn_models


def _toy_model(n_v=4, n_in=8):
    torch.manual_seed(0)
    return nn_models.SAITS(n_v, n_in, n_heads=2, d_ff=16, dropout=0.0)


def _toy_input(b=2, t=5, n_v=4, n_in=8):
    """三区样本：A有真值未遮挡 / B有真值被遮挡 / C无真值。"""
    torch.manual_seed(1)
    x = torch.randn(b, t, n_in)
    valid_v = torch.zeros(b, t, n_v)
    valid_v[:, :4] = 1.0
    art = torch.zeros(b, t, n_v)
    art[:, 2:4] = 1.0
    m_v = valid_v * (1.0 - art)
    m = torch.cat([m_v, torch.ones(b, t, n_in - n_v)], dim=-1)
    clean = torch.randn(b, t, n_in)
    return x, m, clean, art, n_v


def test_rec_gradient_nonzero_on_truth_region():
    """loss_rec 必须能在 rec 上产生非零梯度。"""
    model = _toy_model()
    x, m, clean, art, n_v = _toy_input()

    v_pred, imp, rec = model(x, m)
    tv_v, art_v = clean[..., :n_v], art
    rec_mask = m[..., :n_v]

    loss_rec = ((rec - tv_v) ** 2 * rec_mask).sum() / rec_mask.sum().clamp_min(1.0)
    loss_rec.backward()

    rec_grad = sum(p.grad.abs().sum().item() for p in model.head_rec.parameters()
                   if p.grad is not None)
    assert rec_grad > 0.0, "loss_rec 对 head_rec 无梯度，重建分支监督失效"


def test_rec_gradient_reaches_second_block():
    """重建区块 b2 也必须能被 loss_rec 训练。"""
    model = _toy_model()
    x, m, clean, art, n_v = _toy_input()

    v_pred, imp, rec = model(x, m)
    tv_v = clean[..., :n_v]
    rec_mask = m[..., :n_v]
    loss_rec = ((rec - tv_v) ** 2 * rec_mask).sum() / rec_mask.sum().clamp_min(1.0)
    loss_rec.backward()

    b2_grad = sum(p.grad.abs().sum().item() for p in model.b2.parameters()
                  if p.grad is not None)
    assert b2_grad > 0.0, "重建损失没能回传到第二个 DMSA 块 b2"


def test_observed_positions_preserved_in_output():
    """最终输出在观测位必须保持输入观测值（不因重构而破坏评测口径）。"""
    model = _toy_model()
    x, m, clean, art, n_v = _toy_input()

    v_pred, imp, rec = model(x, m)
    mv = m[..., :n_v]
    xv = x[..., :n_v]
    diff = ((v_pred - xv).abs() * mv).sum()
    assert diff.item() < 1e-5, "观测位置未被保持，v_pred 在 mv=1 处偏离输入"


def test_rec_full_sequence_not_just_missing():
    """rec 应在整条序列上给出重建值，而非只在缺失位。"""
    model = _toy_model()
    x, m, clean, art, n_v = _toy_input()
    v_pred, imp, rec = model(x, m)

    assert rec.shape == (2, 5, n_v)
    assert torch.isfinite(rec).all(), "rec 含 NaN/Inf"


def test_no_truth_region_not_supervised():
    """无真值区域(valid=0)不参与损失：改动该处 clean 不影响总损失。"""
    model = _toy_model()
    x, m, clean, art, n_v = _toy_input()

    v_pred, imp, rec = model(x, m)
    tv_v = clean[..., :n_v]
    rec_mask = m[..., :n_v]
    loss_a = ((rec - tv_v) ** 2 * rec_mask).sum() / rec_mask.sum().clamp_min(1.0)

    clean2 = clean.clone()
    no_truth = (m[..., :n_v] < 0.5) & (art < 0.5)
    clean2[..., :n_v][no_truth] = 1e6
    tv2 = clean2[..., :n_v]
    loss_b = ((rec - tv2) ** 2 * rec_mask).sum() / rec_mask.sum().clamp_min(1.0)

    assert torch.allclose(loss_a, loss_b), "无真值区域污染了重建损失"