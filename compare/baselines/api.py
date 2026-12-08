# -*- coding: utf-8 -*-
"""统一的补全接口：训练（或加载缓存）各方法，返回补全后的 V 场。

模型权重和补全结果都缓存到 outputs，避免重复训练。
"""
import numpy as np
import torch

from common import cfg
from common.data import build_windows, iter_windows
from baselines import classic, nn_models, nn_trainer, gain

CLASSIC = ["zero", "linear", "knn"]
PATCH = ["brits", "saits"]
GRID_TEMPORAL = ["hess", "biconvlstm"]
GRID_FRAME = ["cgan", "dsaunet"]
GRID = GRID_TEMPORAL + GRID_FRAME
GAN = ["gain"]
ALL = CLASSIC + PATCH + GRID + GAN


def _cue_tag(method):
    return "_cue" if (cfg.USE_CUE and method not in CLASSIC) else ""


def _ckpt_path(method, rate):
    return cfg.OUT_DIR / f"ckpt_{method}_{int(rate*100)}{_cue_tag(method)}.pth"


def _cache_path(method, split, rate, limit, ckpt_rate=None):
    # [FIX P1] 缓存文件名纳入 ckpt_rate 与 USE_CUE 标记，防止不同权重/口径静默命中旧缓存
    suffix = f"_{int(limit)}" if limit else ""
    ck_tag = (f"_ck{int(ckpt_rate*100)}"
              if (ckpt_rate is not None and int(round(ckpt_rate * 100)) != int(round(rate * 100))
                  and method not in CLASSIC) else "")
    return cfg.OUT_DIR / (
        f"completed_{method}_{split}_{int(rate*100)}{ck_tag}{_cue_tag(method)}{suffix}.npy")


def _train_single(method, train_windows, val_windows, epochs, lr):
    """按单一 lr 训练一个深度方法，返回 model（GAN 之外的普通 nn.Module）。"""
    if method in PATCH:
        return nn_trainer.train_patch(method, train_windows, epochs,
                                      val_windows=val_windows, lr=lr)
    if method in GRID_TEMPORAL:
        return nn_trainer.train_grid(method, train_windows, epochs,
                                     val_windows=val_windows, lr=lr)
    if method in GRID_FRAME:
        return nn_trainer.train_frame_grid(method, train_windows, epochs,
                                           val_windows=val_windows, lr=lr)
    raise ValueError(f"unknown deep method: {method}")


def _train_model(method, train_windows, val_windows, epochs, rate):
    # GAIN 的 GAN 训练结构不同，暂不接早停 / lr 网格（保持原训练逻辑）
    if method == "gain":
        # [FIX P1] 传入 val_windows 启用验证早停与最佳权重恢复，与其余深度基线完全同口径
        bundle = gain.train_gain(train_windows, epochs, val_windows=val_windows)
        torch.save({"G": bundle["G"].state_dict()}, _ckpt_path(method, rate))
        return {"G": bundle["G"]}

    # 核心对比基线（SAITS/HESS）：lr 网格调优，验证集 MSE 选最优
    if method in cfg.TUNE_LR_GRID:
        best_lr, best_val, best_model = None, float("inf"), None
        for lr in cfg.TUNE_LR_GRID[method]:
            model = _train_single(method, train_windows, val_windows, epochs, lr)
            model.eval()
            val = nn_trainer._val_mse(model, method, val_windows, cfg.DEVICE)
            print(f"  [tune {method}] lr={lr:g} val_mse={val:.5f}")
            if val < best_val:
                best_val, best_lr, best_model = val, lr, model
        torch.save(best_model.state_dict(), _ckpt_path(method, rate))
        print(f"  [tune {method}] 最优 lr={best_lr:g} val_mse={best_val:.5f}")
        return best_model

    # 其余深度方法：单一推荐 lr + 验证集早停
    lr = cfg.METHOD_LR.get(method, cfg.LR)
    model = _train_single(method, train_windows, val_windows, epochs, lr)
    torch.save(model.state_dict(), _ckpt_path(method, rate))
    return model


def _load_model(method, rate, device=cfg.DEVICE):
    ckpt = torch.load(_ckpt_path(method, rate), map_location=device, weights_only=True)
    # 多通道输入：4个物理通道 × PATCH×PATCH
    n_v = cfg.PATCH ** 2
    n_in = cfg.PHYS_CHANNELS * n_v
    if method == "brits":
        model = nn_models.BRITS(n_v, n_in, 64)
        model.load_state_dict(ckpt)
        return model.to(device).eval()
    if method == "saits":
        model = nn_models.SAITS(n_v, n_in)
        model.load_state_dict(ckpt)
        return model.to(device).eval()
    if method in GRID_TEMPORAL:
        model = nn_models.MemoryUNet(base=16, partial=(method == "hess"))
        model.load_state_dict(ckpt)
        return model.to(device).eval()
    if method == "cgan":
        model = nn_models.NestedUNet()
        model.load_state_dict(ckpt)
        return model.to(device).eval()
    if method == "dsaunet":
        model = nn_models.DSAUNet()
        model.load_state_dict(ckpt)
        return model.to(device).eval()
    if method == "gain":
        g = gain.build_g()
        g.load_state_dict(ckpt["G"])
        return {"G": g.to(device).eval()}


def _get_model(method, train_windows, val_windows, epochs, ckpt_rate):
    if _ckpt_path(method, ckpt_rate).exists():
        return _load_model(method, ckpt_rate)
    return _train_model(method, train_windows, val_windows, epochs, ckpt_rate)


def _infer(method, model, win):
    if method in PATCH:
        return nn_trainer.patch_infer(model, win)
    if method in GRID_TEMPORAL:
        return nn_trainer.grid_infer(model, win)
    if method in GRID_FRAME:
        return nn_trainer.frame_grid_infer(model, win)
    return gain.complete(model["G"], win)


def _classic_run(method, win):
    observed = win["valid"] * (1.0 - win["art"])
    if method == "zero":
        return classic.zero_fill(win["x"][..., 0])
    if method == "linear":
        return classic.linear_interp(win["x"][..., 0], observed)
    return classic.knn(win["x"][..., 0], observed)


def completed_v(method, split, rate=cfg.MAIN_RATE,
                 epochs=cfg.EPOCHS, limit=None, train_limit=None,
                 force=False, ckpt_rate=None):
    """返回补全后的 V [N,Tin,H,W]（归一化）。

    rate       : 评估遮挡率（掩码率）
    ckpt_rate  : 加载的模型权重训练遮挡率，默认跟随 rate（训练=评估分布）；
                 缺失率扫描固定用主场景权重时传 ckpt_rate=cfg.MAIN_RATE，
                 此时只换评估掩码、不重新训练。
    """
    if ckpt_rate is None:
        ckpt_rate = rate
    cache = _cache_path(method, split, rate, limit, ckpt_rate=ckpt_rate)
    if cache.exists() and not force:
        return np.load(cache)

    windows = iter_windows(split, rate, limit)
    if method in CLASSIC:
        comp = [_classic_run(method, w) for w in windows]
    else:
        tl = train_limit if train_limit is not None else limit
        train_windows = build_windows("train", ckpt_rate, tl)
        val_windows = build_windows("val", ckpt_rate, cfg.VAL_EVAL_LIMIT)
        model = _get_model(method, train_windows, val_windows, epochs, ckpt_rate)
        # 训练集/验证集用完即释放；推理窗口逐条生成，避免与训练数组内存叠加。
        del train_windows, val_windows
        comp = [_infer(method, model, w) for w in windows]
        del model

    arr = np.stack(comp).astype(np.float32)
    np.save(cache, arr)
    return arr