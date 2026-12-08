# -*- coding: utf-8 -*-
"""GAIN 基线（ICML 2018）：UNetGenerator + PatchGAN，一阶段 GAN 补全。

与其他深度基线口径一致：4 个物理通道输入（V 为补全目标，CNR/SW/Skew 为条件），
只输出/补全 V；固定扇区遮挡、归一化、观测位置保留全部统一。
"""
import numpy as np
import torch

from common import cfg
from untils.data import pad_to, crop_to
from model import UNetGenerator, PatchGANDiscriminator, init_weights
from untils.losses import (
    generate_hint,
    discriminator_loss,
    generator_adv_loss,
    reconstruction_loss,
)


def build_g():
    return UNetGenerator(
        in_channels=8,
        out_channels=1,
        base_filter=cfg.OURS_BASE_FILTER,
        use_cue=False,
        use_nafblock=False,
        use_volformer=False,
        use_axial_w=False,
    )


def _win_tensors(win, device):
    # GAIN 训练用 target 帧单帧，但 UNetGenerator 要求 5D [B,C,T,H,W]，保留 T=1 时间维。
    tf = cfg.TARGET_FRAME
    mobs = win["valid"][tf] * (1.0 - win["art"][tf])          # [H,W] 单帧
    src_arr = win["x_cue"] if cfg.USE_CUE else win["x"]
    xb = np.transpose(src_arr[tf], (2, 0, 1))                  # [C,H,W]
    m4 = np.repeat(mobs[None], cfg.PHYS_CHANNELS, axis=0)      # [C,H,W]
    xb = pad_to(xb)[:, None]                                   # [C,1,H,W] 加时间维
    m4 = pad_to(m4)[:, None]                                   # [C,1,H,W]
    truth = pad_to(win["clean"][tf, ..., 0])[None, None, None]  # [1,1,1,H,W]
    art = pad_to(win["art"][tf])[None, None, None]
    valid = pad_to(win["valid"][tf])[None, None, None]
    given = pad_to(mobs)[None, None, None]
    return (
        torch.tensor(xb[None], device=device),   # [1,C,1,H,W]
        torch.tensor(m4[None], device=device),
        torch.tensor(truth, device=device),
        torch.tensor(art, device=device),
        torch.tensor(valid, device=device),
        torch.tensor(given, device=device),
    )


def _gan_forward(g, xb, mm, tv, gv):
    fake = g(xb, mm)
    return tv * gv + fake * (1 - gv), fake


def _val_gain_mse(g, val_windows, device):
    tot = 0.0
    n = 0.0
    g.eval()
    with torch.no_grad():
        for win in val_windows:
            comp = complete(g, win, device)
            clean = win["clean"][..., 0]
            art = win["art"]
            tot += float(((comp - clean) ** 2 * art).sum())
            n += float(art.sum())
    g.train()
    return tot / max(n, 1.0)


def _train_gan(g, d, windows, epochs, device, val_windows=None, patience=cfg.EARLY_STOP_PATIENCE):
    lr = cfg.METHOD_LR.get("gain", cfg.LR)
    opt_g = torch.optim.Adam(g.parameters(), lr=lr, betas=cfg.BETAS)
    opt_d = torch.optim.Adam(d.parameters(), lr=lr, betas=cfg.BETAS)
    n = len(windows)
    best_val, best_state, bad = float("inf"), None, 0

    for ep in range(epochs):
        g.train(); d.train()
        order = np.random.permutation(n)
        gtot = dtot = 0.0
        cnt = 0
        for s in range(0, n, cfg.BATCH_SIZE):
            xb_l, mm_l, tv_l, art_l, vd_l, gv_l = [], [], [], [], [], []
            for i in order[s:s + cfg.BATCH_SIZE]:
                t = _win_tensors(windows[i], device)
                xb_l.append(t[0]); mm_l.append(t[1]); tv_l.append(t[2])
                art_l.append(t[3]); vd_l.append(t[4]); gv_l.append(t[5])
            xb = torch.cat(xb_l); mm = torch.cat(mm_l)
            tv = torch.cat(tv_l); art = torch.cat(art_l)
            vd = torch.cat(vd_l); gv = torch.cat(gv_l)

            vhat, fake = _gan_forward(g, xb, mm, tv, gv)
            hint = generate_hint(gv[:, :, 0])
            dlogit = d(vhat[:, :, 0].detach(), hint)
            dloss = discriminator_loss(dlogit, gv[:, :, 0], vd[:, :, 0])
            opt_d.zero_grad()
            dloss.backward()
            torch.nn.utils.clip_grad_norm_(d.parameters(), cfg.GRAD_CLIP)
            opt_d.step()

            vhat, fake = _gan_forward(g, xb, mm, tv, gv)
            dlogit = d(vhat[:, :, 0], hint)
            gadv = generator_adv_loss(dlogit, art[:, :, 0], vd[:, :, 0])
            grec = reconstruction_loss(fake, tv, art, vd)
            gloss = gadv + cfg.RECON_WEIGHT * grec

            opt_g.zero_grad()
            gloss.backward()
            torch.nn.utils.clip_grad_norm_(g.parameters(), cfg.GRAD_CLIP)
            opt_g.step()

            gtot += gloss.item(); dtot += dloss.item(); cnt += 1
        if val_windows:
            vmse = _val_gain_mse(g, val_windows, device)
            print(f"  [gain] epoch {ep+1}/{epochs} "
                  f"G={gtot/max(1,cnt):.4f} D={dtot/max(1,cnt):.4f} val_mse={vmse:.5f}")
            if vmse < best_val:
                best_val = vmse
                best_state = {k: v.detach().cpu().clone() for k, v in g.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= patience:
                    print(f"  [gain] 早停 @ epoch {ep+1}")
                    break
        else:
            print(f"  [gain] epoch {ep+1}/{epochs} "
                  f"G={gtot/max(1,cnt):.4f} D={dtot/max(1,cnt):.4f}")
    if best_state is not None:
        g.load_state_dict(best_state)
        print(f"  [gain] 恢复 best（val_mse={best_val:.5f}）")


def train_gain(windows, epochs, device=cfg.DEVICE, val_windows=None):
    g = build_g().to(device)
    d = PatchGANDiscriminator(2, 16).to(device)
    init_weights(g)
    init_weights(d)
    _train_gan(g, d, windows, epochs, device, val_windows=val_windows)
    g.eval()
    return {"G": g, "D": d}


@torch.no_grad()
def complete(g, win, device=cfg.DEVICE):
    # GAIN 每帧都补：把 Tin 帧作为 batch，每帧加 T=1 时间维 [B,C,1,H,W]，分块前向。
    g.eval()
    Tin = win["x"].shape[0]
    mobs = win["valid"] * (1.0 - win["art"])                 # [Tin,H,W]
    src_arr = win["x_cue"] if cfg.USE_CUE else win["x"]
    xb = np.transpose(src_arr, (0, 3, 1, 2))                   # [Tin,C,H,W]
    m4 = np.repeat(mobs[:, None], cfg.PHYS_CHANNELS, axis=1)  # [Tin,C,H,W]
    xb = pad_to(xb)[:, :, None]                               # [Tin,C,1,H,W] 加时间维
    mm = pad_to(m4)[:, :, None]                               # [Tin,C,1,H,W]
    xb = torch.tensor(xb, device=device)
    mm = torch.tensor(mm, device=device)
    outs = []
    for s in range(0, Tin, 8):  # 分块避免 OOM
        outs.append(g(xb[s:s + 8], mm[s:s + 8]))
    fake = torch.cat(outs)                                    # [Tin,1,1,H,W]
    comp = crop_to(fake[:, 0, 0]).cpu().numpy().astype(np.float32)  # [Tin,H,W]
    mobs_np = mobs.astype(np.float32)
    out = mobs_np * win["x"][..., 0] + (1.0 - mobs_np) * comp  # 观测位置保留原值
    return out.astype(np.float32)
