# -*- coding: utf-8 -*-
"""SAITS 三路联合损失的行为测试。

saits_joint_loss 返回顺序：(total, loss_imp, loss_rec)

掩码语义（见 data.py 的窗口定义）：
    valid : 真实有效区域（obs & rel），非全图
    art   : 人为结构遮挡（只落在 target 帧，真值已知）
    m     = valid * (1 - art) → 真观测且未被人为遮挡

三路目标：
    loss_imp : 在 art 位置（人为遮挡处）监督插补分支
    loss_rec : 在 m 位置（有真值未遮挡处）监督重建分支
    loss_out : 在 art 位置监督最终组合输出
"""
import torch

from compare.baselines.saits_loss import saits_joint_loss


def _make_batch(n_v=4, t=6, b=2):
    """构造确定性样本，覆盖三种区域（对应 data.py 的真实窗口语义）：

        A. 有真值、未遮挡 (valid=1, art=0) → m=1
        B. 有真值、被人为遮挡 (valid=1, art=1) → m=0
        C. 无真值 (valid=0, art=0) → m=0，clean 在该处为垃圾值

    时间轴按帧划分：
        frame 0-1 : A 区
        frame 2-3 : B 区（人为遮挡，真值已知）
        frame 4-5 : C 区（无真值）
    """
    torch.manual_seed(0)
    x = torch.randn(b, t, n_v * 2)
    clean = torch.randn(b, t, n_v * 2)

    valid_v = torch.zeros(b, t, n_v)
    valid_v[:, :4] = 1.0                      # A/B 区有真值，C 区无
    art = torch.zeros(b, t, n_v)
    art[:, 2:4] = 1.0                         # B 区被人为遮挡

    m_v = valid_v * (1.0 - art)               # A 区=1，B/C 区=0
    m = torch.cat([m_v, torch.ones(b, t, n_v)], dim=-1)

    v_pred = torch.randn(b, t, n_v, requires_grad=True)
    imp = torch.randn(b, t, n_v, requires_grad=True)
    rec = torch.randn(b, t, n_v, requires_grad=True)
    return x, m, clean, art, v_pred, imp, rec


def test_loss_rec_ignores_artificial_masked_positions():
    """重建损失只在真观测位置(m=1)计算，人工遮挡位(art=1)的 rec 取值不应影响它。"""
    n_v = 4
    x, m, clean, art, v_pred, imp, rec = _make_batch(n_v)
    assert art.any(), "测试前置：必须存在人工遮挡位置"

    rec2 = rec.clone()
    rec2[art > 0] += 100.0

    _, _, loss_rec_a = saits_joint_loss(v_pred, imp, rec, x, m, clean, art, n_v)
    _, _, loss_rec_b = saits_joint_loss(v_pred, imp, rec2, x, m, clean, art, n_v)

    assert torch.allclose(loss_rec_a, loss_rec_b), (
        "人工遮挡位置不应计入重建损失，但改动这些位置改变了 loss_rec"
    )


def test_loss_rec_responds_to_rec_values_on_truth_region():
    """重建损失必须对"有真值未遮挡"位置(m=1)的 rec 取值敏感。"""
    n_v = 4
    x, m, clean, art, v_pred, imp, rec = _make_batch(n_v)
    m_v = m[..., :n_v]
    assert (m_v > 0).any(), "测试前置：必须存在有真值未遮挡区域"

    rec2 = rec.clone()
    rec2[m_v > 0] += 100.0

    _, _, loss_rec_a = saits_joint_loss(v_pred, imp, rec, x, m, clean, art, n_v)
    _, _, loss_rec_b = saits_joint_loss(v_pred, imp, rec2, x, m, clean, art, n_v)

    assert not torch.allclose(loss_rec_a, loss_rec_b), (
        "重建损失对 m=1 区域的 rec 取值不敏感，说明监督区域取错了"
    )


def test_loss_rec_is_not_identically_zero():
    """重建损失必须非零且可反传，防止掩码取错导致分支完全失活。"""
    n_v = 4
    x, m, clean, art, v_pred, imp, rec = _make_batch(n_v)
    _, _, loss_rec = saits_joint_loss(v_pred, imp, rec, x, m, clean, art, n_v)

    assert loss_rec.item() > 0.0, "重建损失恒为 0，重建块将无法更新"
    assert loss_rec.requires_grad, "重建损失失去计算图，无法反传"


def test_imp_loss_uses_art_positions():
    """插补损失应在人工遮挡位置计算（这是插补块的学习目标）。"""
    n_v = 4
    x, m, clean, art, v_pred, imp, rec = _make_batch(n_v)
    imp2 = imp.clone()
    imp2[art > 0] += 100.0

    _, loss_imp_a, _ = saits_joint_loss(v_pred, imp, rec, x, m, clean, art, n_v)
    _, loss_imp_b, _ = saits_joint_loss(v_pred, imp2, rec, x, m, clean, art, n_v)

    assert not torch.allclose(loss_imp_a, loss_imp_b), (
        "插补损失必须对人工遮挡位置的取值敏感"
    )


def test_out_loss_uses_art_positions():
    """最终输出损失应在人工遮挡位置计算（与评测口径一致）。"""
    n_v = 4
    x, m, clean, art, v_pred, imp, rec = _make_batch(n_v)
    vp2 = v_pred.clone()
    vp2[art > 0] += 100.0

    total_a, _, _ = saits_joint_loss(v_pred, imp, rec, x, m, clean, art, n_v)
    total_b, _, _ = saits_joint_loss(vp2, imp, rec, x, m, clean, art, n_v)

    assert not torch.allclose(total_a, total_b), (
        "最终输出损失必须对人工遮挡位置的取值敏感"
    )


def test_total_equals_sum_of_three_terms():
    """总损失应严格等于三路之和。"""
    n_v = 4
    x, m, clean, art, v_pred, imp, rec = _make_batch(n_v)
    total, loss_imp, loss_rec = saits_joint_loss(
        v_pred, imp, rec, x, m, clean, art, n_v)

    tv_v = clean[..., :n_v]
    loss_out = ((v_pred - tv_v) ** 2 * art).sum() / art.sum().clamp_min(1.0)
    assert torch.allclose(total, loss_imp + loss_rec + loss_out, rtol=1e-6), (
        "总损失不等于三路之和"
    )


def test_no_truth_region_never_enters_any_loss():
    """无真值区域(valid=0 → m=0)的 clean 是垃圾值，绝不能影响任何一路损失。

    这是本题最关键的约束：clean 仅在 valid 处有意义，其余位置无所谓，
    任何一路损失若误用了这些位置，都会把噪声当监督信号。
    """
    n_v = 4
    x, m, clean, art, v_pred, imp, rec = _make_batch(n_v)

    no_truth = (m[..., :n_v] < 0.5) & (art < 0.5)
    assert no_truth.any(), "测试前置：必须存在无真值且未遮挡的区域"

    clean2 = clean.clone()
    clean2[..., :n_v][no_truth] = 1e6

    t1, imp1, rec1 = saits_joint_loss(v_pred, imp, rec, x, m, clean, art, n_v)
    t2, imp2, rec2 = saits_joint_loss(v_pred, imp, rec, x, m, clean2, art, n_v)

    assert torch.allclose(t1, t2), "无真值区域的 clean 影响了总损失"
    assert torch.allclose(imp1, imp2), "无真值区域污染了插补损失"
    assert torch.allclose(rec1, rec2), "无真值区域污染了重建损失"


def test_rec_loss_uses_only_observed_with_truth():
    """在无真值处改 rec 不应影响重建损失。"""
    n_v = 4
    x, m, clean, art, v_pred, imp, rec = _make_batch(n_v)

    no_truth = (m[..., :n_v] < 0.5) & (art < 0.5)
    rec2 = rec.clone()
    rec2[no_truth] += 100.0

    _, _, loss_rec_a = saits_joint_loss(v_pred, imp, rec, x, m, clean, art, n_v)
    _, _, loss_rec_b = saits_joint_loss(v_pred, imp, rec2, x, m, clean, art, n_v)

    assert torch.allclose(loss_rec_a, loss_rec_b), (
        "无真值区域不应参与重建损失"
    )