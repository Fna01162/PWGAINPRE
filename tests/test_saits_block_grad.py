# -*- coding: utf-8 -*-
"""SAITS 模块级测试：验证三路损失的梯度支撑集与模型前向的梯度流一致。

核心不变量：
  loss_rec 必须能在 rec 上产生非零梯度，从而让第二个 DMSA 块(重建块)真正被训练。
"""
import torch

from compare.baselines import nn_models


def _toy_model(n_v=4, n_in=8):
    torch.manual_seed(0)
    return nn_models.SAITS(n_v, n_in, n_heads=2, d_ff=16, dropout=0.0)


def _toy_input(b=2, t=5, n_v=4, n_in=8):
    torch.manual_seed(1)
    x = torch.randn(b, t, n_in)
    valid = (torch.rand(b, t, n_v) > 0.2).float()
    art = (torch.rand(b, t, n_v) > 0.5).float() * (1.0 - valid)
    m_v = valid * (1.0 - art)
    m = torch.cat([m_v, torch.ones(b, t, n_in - n_v)], dim=-1)
    clean = torch.randn(b, t, n_in)
    return x, m, clean, art, n_v


def test_rec_gradient_reaches_second_block():
    """重建块的 loss 必须能回传到 b2（第二个 DMSA 块）。"""
    model = _toy_model()
    x, m, clean, art, n_v = _toy_input()

    v_pred, imp, rec = model(x, m)
    tv_v, art_v, mv = clean[..., :n_v], art, m[..., :n_v]

    rec_mask = mv * (1.0 - art_v)
    loss_rec = ((rec - tv_v) ** 2 * rec_mask).sum() / rec_mask.sum().clamp_min(1.0)
    loss_rec.backward()

    b2_grad = sum(p.grad.abs().sum().item() for p in model.b2.parameters()
                  if p.grad is not None)
    assert b2_grad > 0.0, (
        "重建损失没能回传到第二个 DMSA 块；rec 与 v_pred 的梯度支撑集互斥"
    )


def test_combined_output_gradient_covers_both_branches():
    """最终输出损失应同时训练插补块与重建块。"""
    model = _toy_model()
    x, m, clean, art, n_v = _toy_input()

    v_pred, imp, rec = model(x, m)
    tv_v, art_v = clean[..., :n_v], art
    loss_out = ((v_pred - tv_v) ** 2 * art_v).sum() / art_v.sum().clamp_min(1.0)
    loss_out.backward()

    b1_grad = sum(p.grad.abs().sum().item() for p in model.b1.parameters()
                  if p.grad is not None)
    b2_grad = sum(p.grad.abs().sum().item() for p in model.b2.parameters()
                  if p.grad is not None)
    assert b1_grad > 0.0, "最终输出损失未能训练插补块 b1"
    assert b2_grad > 0.0, "最终输出损失未能训练重建块 b2"