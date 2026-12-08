import os
import sys
import csv
import types
import platform
import time
import torch
import torch.nn as nn
from tqdm import tqdm
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')  # 非交互式后端
import matplotlib.pyplot as plt

from config import Config
from untils.data import SlidingWindowDataset, Normalizer, build_generator_inputs, make_obs_rel, PAD_LEFT, BAD_RAYS
from model import UNetGenerator, PatchGANDiscriminator
from predictor import WindFieldPredictor
from untils.losses import masked_prediction_loss, reconstruction_loss, generator_adv_loss, discriminator_loss, tv_loss, generate_hint
from untils.data import generate_pure_structural_missing_mask, _continuous_ray_mask, _calibrate_missing
from untils.data import generate_v2d_structural_missing_mask
from untils.refiner import ResidualRefiner, apply_refiner
from untils.pred_input import (select_pred_v_series, resolve_mode,
                               isolate_output_dir)
from untils.joint_wavelet import (resolve_wave, isolate_output_dir as isolate_wave_dir,
                                  target_wavelet_loss)
from test_joint import evaluate_on_test, azimuth_linear_interpolation
from train import make_training_cue, build_contextual_fusion


def _install_safe_stdout(force_utf8=True):
    """规避 Windows GBK 终端打印 emoji 时抛 UnicodeEncodeError 导致进程崩溃。

    策略：
      1. 若可用，把 stdout/stderr 重新绑定为 utf-8（force_utf8=True 时优先尝试）；
      2. 绑定失败（如被重定向到不支持 utf-8 的管道/文件）时，保留原编码但放宽
         errors 处理：把不可编码字符替换为 ascii 标记，避免崩溃。
    """
    if force_utf8:
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
            return
        except Exception:
            pass
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except Exception:
            pass


_install_safe_stdout()


def set_seed(seed=42):
    """
    设置全局随机种子以确保结果可复现。
    """
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # [速度] 固定输入形状下让 cuDNN 自动挑选最快卷积算法。
        # random seed 已保证可复现；卷积算法选择的浮点结合顺序差异在 MAE
        # 上报精度（4 位小数）下不可见。需要严格 bit 级复现时设环境变量
        # PWGAIN_CUDNN_DETERMINISTIC=1、PWGAIN_CUDNN_BENCHMARK=0。
        torch.backends.cudnn.benchmark = os.environ.get(
            "PWGAIN_CUDNN_BENCHMARK", "1").strip().lower() not in ("0", "false", "no")
        torch.backends.cudnn.deterministic = os.environ.get(
            "PWGAIN_CUDNN_DETERMINISTIC", "0").strip().lower() in ("1", "true", "yes")


def _infer_refiner_cfg_from_in_ch(in_ch, cfg):
    """按 Refiner 的 in_channels 反推 (phys_channels, n_wavelet_levels)。

    Refiner 输入 = phys_channels + 5(几何3 + 掩码2) + wavelet_feature_channels(levels)。
    预训练时的 wavelet 层数可能与当前 config 不同，硬匹配会把预训练 R 误判为不兼容。
    """
    from untils.wavelet import wavelet_feature_channels as _wfc
    default_phys = int(cfg.phys_channels)
    default_levels = int(getattr(cfg, 'n_wavelet_levels', 1))
    if not getattr(cfg, 'use_wavelet', True):
        return (default_phys, default_levels) if in_ch == default_phys + 5 else (None, None)
    if default_phys + 5 + _wfc(default_levels) == in_ch:
        return default_phys, default_levels
    for levels in range(1, 5):
        phys = in_ch - 5 - _wfc(levels)
        if 1 <= phys <= default_phys:
            return phys, levels
    return None, None


def load_refiner_from_checkpoint(ckpt_path, cfg, device):
    """从外部 checkpoint 加载与当前配置通道匹配的 Refiner（供 C 链路复用 D 链路的 R）。

    [FIX] 通道不匹配时不再直接跳过，而是按 ckpt 实际 in_channels 反推
    (phys_channels, n_wavelet_levels) 后加载 —— 否则预训练 G_best 里那个
    与冻结 G 配套的 R 会被判成"不兼容"而丢弃，C 转而抓 D 的 R（分布不匹配，
    会把补全从 0.05 拉到 0.42）。

    Returns:
        (R, refiner_phys_channels, refiner_n_wavelet_levels)；
        路径不存在 / 无 refiner 键 / 完全无法反推时返回 (None, cfg 值, cfg 值)。
    """
    phys = int(cfg.phys_channels)
    wl = int(getattr(cfg, 'n_wavelet_levels', 1))

    if not ckpt_path or not os.path.exists(ckpt_path):
        return None, phys, wl
    try:
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    except Exception as e:
        print(f"⚠️  Failed to load Refiner source {ckpt_path}: {e}")
        return None, phys, wl

    ref_state = ck.get('refiner', None)
    if ref_state is None:
        print(f"ℹ️  No refiner in {ckpt_path}, Refiner skipped")
        return None, phys, wl

    enc1 = ref_state.get('enc1.0.conv.weight', None)
    if enc1 is None:
        print(f"⚠️  Cannot infer in_channels from {ckpt_path}, Refiner skipped")
        return None, phys, wl

    in_ch = int(enc1.shape[1])
    phys_i, wl_i = _infer_refiner_cfg_from_in_ch(in_ch, cfg)
    if phys_i is None:
        print(f"⚠️  Refiner from {ckpt_path}: in_channels={in_ch} 无法反推配置，Refiner skipped")
        return None, phys, wl
    if (phys_i, wl_i) != (phys, wl):
        print(f"ℹ️  Refiner from {ckpt_path}: in_channels={in_ch} 与当前配置"
              f"(phys={phys}, levels={wl})不符，按 phys={phys_i}, levels={wl_i} 适配")

    base_filter = int(enc1.shape[0])
    R = ResidualRefiner(in_channels=in_ch, base_filter=base_filter).to(device)
    R.load_state_dict(ref_state)
    R.eval()
    print(f"✅ Refiner loaded from {ckpt_path}: in_channels={in_ch}, "
          f"base_filter={base_filter}, phys={phys_i}, levels={wl_i}")
    return R, phys_i, wl_i


def save_checkpoint(epoch, G, D, P, R, norm, cfg, is_best=False, is_last=False, save_epoch_ckpt=False):
    """保存模型检查点。

    [P0-4 FIX] 保存粒度由调用方控制：
      - is_best=True  → joint_best.pth
      - is_last=True  → joint_last.pth
      - save_epoch_ckpt=True → joint_epoch_{epoch+1:03d}.pth（仅每 save_every_n_epochs 保存）
    不再每 epoch 无条件写全量 checkpoint。
    """
    state = {
        'epoch': epoch,
        'model': G.state_dict(),
        'discriminator': D.state_dict(),
        'predictor': P.state_dict(),
        'normalizer': norm,
        'cfg': cfg
    }

    # [FIX] 保存 Refiner 权重（如果存在）
    if R is not None:
        state['refiner'] = R.state_dict()

    # 保存最佳模型
    if is_best:
        best_path = os.path.join(cfg.output_dir, 'joint_best.pth')
        torch.save(state, best_path)
        print(f"✅ Saved best model to {best_path}")

    # 保存最后一个模型
    if is_last:
        last_path = os.path.join(cfg.output_dir, 'joint_last.pth')
        torch.save(state, last_path)

    # 定期保存checkpoint：仅当调用方显式要求时才保存
    if save_epoch_ckpt:
        checkpoint_path = os.path.join(cfg.output_dir, f'joint_epoch_{epoch+1:03d}.pth')
        torch.save(state, checkpoint_path)
        print(f"💾 Saved periodic checkpoint to {checkpoint_path}")


def plot_training_curves(history_path, output_dir):
    """绘制训练曲线图"""
    epochs = []
    pred_losses = []

    with open(history_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            epochs.append(int(row['epoch']))
            pred_losses.append(float(row['pred_mae']))

    # 绘制预测损失曲线
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, pred_losses, 'b-', label='Prediction MAE', linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('Joint Training - Prediction Loss', fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    # 保存图片
    loss_plot_path = os.path.join(output_dir, 'loss_joint.png')
    plt.savefig(loss_plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"📊 Saved training curves to {loss_plot_path}")


def _make_loader(dataset, batch_size, shuffle, num_workers, prefetch=False):
    """统一构造 DataLoader；num_workers>0 时开启 pin_memory 与 persistent_workers。

    prefetch=True（num_workers=0 的 Windows 线程预取场景）时也开 pin_memory：
    DataLoader 会在 __next__ 里做 pinned 拷贝，预取线程执行它可让 H2D 前的
    拷贝与主线程 GPU 计算重叠，同时 pinned 内存使后续 .to(device) 走 DMA 更快。
    """
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=(num_workers > 0) or prefetch,
        persistent_workers=(num_workers > 0),
    )


def _resolve_num_workers(dataset, batch_size, num_workers):
    """确定 num_workers；多进程不可用时自动回退 0。

    服务器(Linux) 上多进程可并行读数据与归一化，显著提速；Windows 的
    DataLoader 多进程依赖 shm.dll，部分环境会启动即崩，这里用「构造 loader +
    取一个 batch」做一次探测，失败则回退 0，并支持用环境变量
    PWGAIN_NUM_WORKERS 覆盖。
    """
    nw = int(os.environ.get("PWGAIN_NUM_WORKERS", str(num_workers)))
    if nw <= 0:
        return 0
    try:
        probe = _make_loader(dataset, batch_size, True, nw)
        it = iter(probe)
        try:
            next(it)
        finally:
            if hasattr(it, "_shutdown_workers"):
                it._shutdown_workers()
        return nw
    except Exception as e:
        print(f"⚠️  num_workers={nw} 不可用（{type(e).__name__}: {e}），回退为 0")
        return 0


# [速度] 线程预取开关：Windows 无多进程（num_workers 回退 0）时，用 1 个 daemon
# 线程在后台预取下一 batch，把 __getitem__ 的 numpy 切片/归一化/pad 与主线程的
# GPU 前向反向重叠，隐藏 data 阶段的等待时间。PWGAIN_PREFETCH=0 可关闭。
_PREFETCH = os.environ.get("PWGAIN_PREFETCH", "1").strip().lower() not in ("0", "false", "no")


class _PrefetchLoader:
    """线程预取包装器：num_workers=0（Windows 无多进程）时的替代方案。

    DataLoader 多进程在 Windows 依赖 shm.dll，不可用会回退 num_workers=0，
    此时 __getitem__ 完全串行、且与 GPU 前向反向不重叠，单步白白多等约 1/3 的
    数据加载时间。这里用 1 个 daemon 线程在后台执行 iter(loader) 并放入有界
    队列，主线程只消费队列：numpy 的大块矢量化操作（pad/concatenate/transpose）
    内部会释放 GIL，torch 的 GPU kernel 同样释放 GIL，因此能获得真实重叠。
    """
    def __init__(self, loader, maxsize=2):
        self.loader = loader
        self.maxsize = maxsize

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        import queue
        import threading
        _END = object()
        it = iter(self.loader)
        q = queue.Queue(maxsize=self.maxsize)

        def _worker():
            try:
                for item in it:
                    q.put(item)
            except Exception as e:  # worker 异常转发给主线程，避免静默死锁
                q.put(e)
            finally:
                q.put(_END)

        threading.Thread(target=_worker, name="prefetch-loader", daemon=True).start()
        while True:
            item = q.get()
            if item is _END:
                return
            if isinstance(item, Exception):
                raise item
            yield item


# [性能剖析] 环境变量 PWGAIN_PROFILE_STEP=1 时，逐 step 统计四段耗时并打印：
#   data(等待/加载下一个 batch) → mask(坏射线清零+掩码生成) → fwd(GPU前向) → bwd(反向+更新)
_PROFILE_STEP = os.environ.get("PWGAIN_PROFILE_STEP", "0").strip().lower() in ("1", "true", "yes")


def train_joint(chain_mode=None):
    # 链路模式统一由 Config 管理（决定输出目录，训练与测试必须一致）
    cfg = Config(chain_mode=chain_mode)
    set_seed(cfg.random_seed)
    device = cfg.device

    # [口径] 预测器输入组装方式：recon（G 整窗重建，原行为）/ fill（只填孔）
    # 落进 cfg.__dict__ 后会随 checkpoint 一起保存，推理端据此恢复，保证可复现。
    cfg.pred_input_mode = resolve_mode(cfg)
    isolate_output_dir(cfg)

    # [高频] 联合阶段的小波损失：默认 0 = 关闭，不改变任何已有训练行为。
    # 预训练有小波项（train.py:140），联合阶段原来没有，导致 W-HFF/PSD/差分 RMS 不涨。
    cfg.joint_wavelet_weight, cfg.joint_wavelet_hf_only = resolve_wave(cfg)
    isolate_wave_dir(cfg)

    # ==================== 链路配置 (A3: 四链路开关) ====================
    chain_mode = cfg.chain_mode
    # 支持的链路模式（见 Config.CHAIN_MODES）:
    # "A" - 直接预测（无补全，缺失处归零）
    # "B" - 线性插值补全 + 预测
    # "C" - GAIN补全（冻结G）+ 预测
    # "D" - 联合训练（Ours，G和P都训练）

    freeze_G = (chain_mode == "C")  # C链路冻结G
    use_completion = (chain_mode in ["B", "C", "D"])  # 是否使用补全
    use_gan = (chain_mode in ["C", "D"])  # 是否使用GAIN（非线性补全）
    train_G = (chain_mode == "D") and not freeze_G  # D链路且未冻结时训练G

    print(f"\n{'='*60}")
    print(f"Joint Training Configuration:")
    print(f"  Device: {device}")
    print(f"  Chain Mode: {chain_mode} ({'Direct' if chain_mode=='A' else 'Linear' if chain_mode=='B' else 'Frozen-GAIN' if chain_mode=='C' else 'Joint-Training(Ours)'})")
    print(f"  Freeze G: {freeze_G}, Train G: {train_G}")
    print(f"  Epochs: {cfg.epochs}")
    print(f"  Batch Size: {cfg.batch_size}")
    print(f"  Learning Rate: {cfg.lr}")
    print(f"  Input Steps: {cfg.input_steps}, Pred Steps: {cfg.pred_steps}")
    print(f"  Lambda Pred: {cfg.lambda_pred}, Recon Weight: {cfg.recon_weight}")
    print(f"  Pred Input Mode: {cfg.pred_input_mode}"
          f" ({'G 整窗重建' if cfg.pred_input_mode == 'recon' else '只填孔、其余用观测'})")
    print(f"  Joint Wavelet: weight={cfg.joint_wavelet_weight:g}"
          f" ({'仅 LH/HL/HH 高频子带' if cfg.joint_wavelet_hf_only else '四子带等权'})"
          f"{' [关闭]' if cfg.joint_wavelet_weight <= 0 else ''}")
    print(f"  Output Dir: {cfg.output_dir}")
    print(f"{'='*60}\n")

    # 1. 数据加载与归一化
    print("Loading data for normalizer...")
    train_data_raw = np.load(cfg.train_npy)
    obs, rel = make_obs_rel(train_data_raw, cfg.phys_channels)
    # C 链冻结预训练 G/R 时必须沿用预训练 normalizer：G 的输入分布和输出反归一化
    # 都是按 G_best 里那套 lo/hi/mean/std 训练出来的，重新 fit 会让冻结 G 直接 OOD。
    if (chain_mode == "C" and cfg.gain_pretrain_path
            and os.path.exists(cfg.gain_pretrain_path)):
        print(f"🔒 Chain C: 使用预训练 normalizer：{cfg.gain_pretrain_path}")
        _pk = torch.load(cfg.gain_pretrain_path, map_location="cpu", weights_only=False)
        _pre_norm = _pk.get("normalizer")
        if _pre_norm is None:
            raise RuntimeError(
                "C 链需要预训练 normalizer，但 G_best.pth 里没有 normalizer 字段；"
                "请检查预训练权重是否完整。")
        norm = Normalizer(cfg.normalize, cfg.clip_percentile, cfg.phys_channels)
        _src = _pre_norm if isinstance(_pre_norm, dict) else _pre_norm.__dict__
        for _k, _v in _src.items():
            setattr(norm, _k, _v)
        print(f"✅ Pretrain normalizer loaded: lo={norm.lo}, hi={norm.hi}")
    else:
        norm = Normalizer(cfg.normalize, cfg.clip_percentile, cfg.phys_channels)
        norm = norm.fit(train_data_raw, obs)
    del train_data_raw, obs, rel

    # [FIX] 必须在创建dataset之前定义actual_pred_steps！
    actual_pred_steps = max(cfg.multi_step_predictions) if hasattr(cfg, 'multi_step_predictions') else cfg.pred_steps

    train_dataset = SlidingWindowDataset(
        cfg.train_npy, normalizer=norm,
        input_steps=cfg.input_steps, pred_steps=actual_pred_steps,  # [FIX] 使用多步最大值
        phys_channels=cfg.phys_channels
    )
    # [速度] num_workers>0 时并行加载数据并预取，pin_memory 加速 H2D 拷贝、
    # persistent_workers 复用 worker 进程（避免每 epoch 重新 fork）。
    # Windows 下多进程可能因 shm.dll 失败，_resolve_num_workers 会探测并自动回退 0。
    effective_num_workers = _resolve_num_workers(
        train_dataset, cfg.batch_size, cfg.num_workers)
    if platform.system() == 'Windows' and effective_num_workers == 0 and cfg.num_workers > 0:
        print(f"⚠️  Windows 系统检测到，num_workers 从 {cfg.num_workers} 强制设为 0（避免 DLL 加载错误）")
    # [速度] Windows 下 num_workers 回退 0 时，用后台线程预取下一 batch，
    # 让 __getitem__ 的 numpy 切片/归一化/pad 与 GPU 前向反向重叠（实测可隐藏
    # data 阶段约 1/3 的耗时）。PWGAIN_PREFETCH=0 可关闭。
    use_prefetch = (effective_num_workers == 0) and _PREFETCH
    train_loader = _make_loader(
        train_dataset, cfg.batch_size, shuffle=True,
        num_workers=effective_num_workers, prefetch=use_prefetch)
    if use_prefetch:
        train_loader = _PrefetchLoader(train_loader)
        print(f"🚀 线程预取已启用：data 加载将在后台线程与 GPU 计算重叠（num_workers=0 替代方案）")

    # 尝试加载验证集（用于early stopping和最佳模型选择）
    val_loader = None
    if os.path.exists(cfg.val_npy):
        val_dataset = SlidingWindowDataset(
            cfg.val_npy, normalizer=norm,
            input_steps=cfg.input_steps, pred_steps=actual_pred_steps,
            phys_channels=cfg.phys_channels
        )
        val_loader = _make_loader(
            val_dataset, cfg.batch_size, shuffle=False,
            num_workers=effective_num_workers)
        print(f"✅ Validation dataset loaded: {len(val_dataset)} samples")
    else:
        print(f"⚠️  Validation dataset not found: {cfg.val_npy}")

    # 测试集评估已拆分到 test_joint.py（训练结束后请运行 python test_joint.py <链模式>）

    # 2. 网络初始化
    G = UNetGenerator(cfg.phys_channels * 2, 1, cfg.base_filter,
                      use_cue=getattr(cfg, 'use_cue', True),
                      use_nafblock=getattr(cfg, 'use_nafblock', True),
                      use_axial_w=getattr(cfg, 'use_axial_w', True)).to(device)
    # D 的输入是 cat(v, hint) -> 2通道，不是 phys_channels*2
    D = PatchGANDiscriminator(in_channels=2).to(device)
    # P 支持多步预测（actual_pred_steps已在前面定义）
    # [口径] predictor 只用风速通道 V（1 通道），不喂物理通道/掩码
    P = WindFieldPredictor(input_channels=1, hidden_channels=cfg.hidden_channels,
                           num_layers=cfg.num_layers, kernel_size=3,
                           pred_steps=actual_pred_steps).to(device)

    # Refiner：小波+几何/物理条件引导的残差修正网络
    R = None
    refiner_ckpt = None  # 先保存 refiner 权重，用于推断 in_channels

    # 3. 加载预训练GAIN模型 (C/D链路需要)
    if use_gan and cfg.gain_pretrain_path and os.path.exists(cfg.gain_pretrain_path):
        print(f"\n📦 Loading pre-trained GAIN from: {cfg.gain_pretrain_path}")
        ckpt = torch.load(cfg.gain_pretrain_path, map_location=device, weights_only=False)

        if 'model' in ckpt:
            G.load_state_dict(ckpt['model'])
        elif 'generator' in ckpt:
            G.load_state_dict(ckpt['generator'])
        else:
            G.load_state_dict(ckpt)

        if 'discriminator' in ckpt:
            D.load_state_dict(ckpt['discriminator'])

        # [FIX] 先提取 refiner 权重（如果存在）
        if 'refiner' in ckpt:
            refiner_ckpt = ckpt['refiner']
            print(f"✅ Found refiner weights in checkpoint: {len(refiner_ckpt)} tensors")

        print("✅ Pre-trained GAIN loaded successfully!")
    elif use_gan and cfg.gain_pretrain_path:
        print(f"⚠️  Warning: Pretrain path not found: {cfg.gain_pretrain_path}")
        print("   Training from scratch...")

    # [FIX] 创建 Refiner（支持从 checkpoint 加载或根据配置新建）
    refiner_phys_channels = cfg.phys_channels  # Refiner实际使用的物理通道数
    refiner_n_wavelet_levels = int(getattr(cfg, 'n_wavelet_levels', 1))  # 小波层数
    use_checkpoint_refiner = True  # 是否尝试加载预训练权重

    if use_gan:
        if refiner_ckpt is not None:
            # 从预训练权重的 enc1.conv.weight 推断输入通道数
            enc1_weight = refiner_ckpt.get('enc1.0.conv.weight', None)
            if enc1_weight is not None:
                in_ch_from_ckpt = enc1_weight.shape[1]
                print(f"📐 Inferring Refiner in_channels from checkpoint: {in_ch_from_ckpt}")

                # 计算当前配置期望的 in_channels
                from untils.wavelet import wavelet_feature_channels as _wfc
                if getattr(cfg, 'use_wavelet', True):
                    current_wl = _wfc(refiner_n_wavelet_levels)
                else:
                    current_wl = 0
                expected_in_ch = cfg.phys_channels + 5 + current_wl

                print(f"📊 Current config expects: in_channels={expected_in_ch}")
                print(f"   (phys={cfg.phys_channels} + geom+mask=5 + wavelet_{refiner_n_wavelet_levels}lvl={current_wl})")

                # 检查是否完全匹配
                if in_ch_from_ckpt == expected_in_ch:
                    # ✅ 完全匹配：直接加载
                    print("✅ Checkpoint matches current config perfectly!")
                    R = ResidualRefiner(in_channels=in_ch_from_ckpt,
                                       base_filter=getattr(cfg, 'refiner_base_filter', 16)).to(device)
                    R.load_state_dict(refiner_ckpt)
                    print(f"✅ Refiner loaded: {len(refiner_ckpt)} tensors, in_channels={in_ch_from_ckpt}")
                else:
                    # ❌ 不匹配
                    print(f"\n⚠️  Configuration mismatch detected!")
                    print(f"     Checkpoint:  in_channels={in_ch_from_ckpt} (trained with different config)")
                    print(f"     Current:     in_channels={expected_in_ch} (based on your config)")

                    if freeze_G:
                        # C 链路：G 是冻结的预训练 G，R 必须与它配套 —— 不能丢弃换成 D 的 R。
                        # 预训练时的 wavelet 层数可能和当前 config 不同，这里按 ckpt 的
                        # 实际 in_channels 反推后加载，保证 R 和 G 是同一次预训练的产物。
                        _phys_i, _wl_i = _infer_refiner_cfg_from_in_ch(in_ch_from_ckpt, cfg)
                        if _phys_i is not None:
                            R = ResidualRefiner(in_channels=in_ch_from_ckpt,
                                                base_filter=getattr(cfg, 'refiner_base_filter', 16)).to(device)
                            R.load_state_dict(refiner_ckpt)
                            refiner_phys_channels = _phys_i
                            refiner_n_wavelet_levels = _wl_i
                            print(f"✅ Chain C: Refiner 按预训练实际配置加载 "
                                  f"(in_channels={in_ch_from_ckpt}, phys={_phys_i}, levels={_wl_i})")
                        else:
                            print(f"\n🔒 Chain C: 无法反推 Refiner 配置，回退 R=None（不会去用 D 的 R）\n")
                            R = None
                    else:
                        # D链路：保持随机初始化并从头训练（参与联合优化）
                        print(f"\n🔧 Decision: Creating NEW Refiner with current config (ignoring checkpoint weights)")
                        print(f"   → This means the Refiner will be randomly initialized and trained from scratch")
                        print(f"   → You may need more epochs for convergence\n")

                        R = ResidualRefiner(in_channels=expected_in_ch,
                                           base_filter=getattr(cfg, 'refiner_base_filter', 16)).to(device)
                        print(f"✅ New Refiner created: in_channels={expected_in_ch} (randomly initialized)")
                        print(f"   Wavelet levels: {refiner_n_wavelet_levels}, Phys channels: {cfg.phys_channels}")
                        # [FIX P1-4] 仅在新建随机 Refiner 时使用 cfg 默认值，避免覆盖 Chain C 反推的 _phys_i
                        refiner_phys_channels = cfg.phys_channels
            else:
                print("⚠️  Cannot infer in_channels from checkpoint, using config")
                R = None
        else:
            print("ℹ️  No refiner weights in checkpoint")
            R = None

        # 如果还没有创建 R（没有 checkpoint 或无法推断）：
        #   C链路：优先复用 D 链路（联合训练）训好的 Refiner，通道匹配才加载；
        #          加载不到则跳过 Refiner（绝不用随机初始化的冻结 Refiner 污染补全结果）
        #   D链路：按配置新建随机 Refiner，参与联合训练
        if R is None:
            if freeze_G:
                # C 链路：R 必须来自预训练 G_best（和冻结的 G 是同一次训练的产物）。
                # [FIX] 这里原来默认去 D 的 joint_best 抓 R，但 D 的 R 是在 D 训练后的
                # G 输出上拟合的，与冻结的预训练 G 分布不一致，会让补全从 0.05 掉到 0.42。
                # 现在优先级：refiner_pretrain_path（显式指定）> gain_pretrain_path 自带的 R；
                # 两者都拿不到就明确跳过，不再静默回落 D。
                _rp = getattr(cfg, 'refiner_pretrain_path', '')
                _gp = getattr(cfg, 'gain_pretrain_path', '')
                src = _rp if _rp else (_gp if (_gp and os.path.exists(_gp)) else '')
                if src:
                    R, refiner_phys_channels, refiner_n_wavelet_levels = \
                        load_refiner_from_checkpoint(src, cfg, device)
                if R is None:
                    print("ℹ️  Chain C: Refiner skipped —— 预训练 G_best 里没有可用 R。\n"
                          "   → 如需复用 D 的 R，请显式设 cfg.refiner_pretrain_path 指向 D 的 joint_best.pth。")
            else:
                phys_ch = cfg.phys_channels
                geom_ch = 3  # Range, sinθ, cosθ
                mask_ch = 2  # given_mask, rel_mask
                base_ch = phys_ch + geom_ch + mask_ch
                if getattr(cfg, 'use_wavelet', True):
                    from untils.wavelet import wavelet_feature_channels as _wfc2
                    wl = _wfc2(int(getattr(cfg, 'n_wavelet_levels', 1)))
                else:
                    wl = 0
                in_ch = base_ch + wl
                R = ResidualRefiner(in_channels=in_ch, base_filter=getattr(cfg, 'refiner_base_filter', 16)).to(device)
                print(f"✅ ResidualRefiner created from config: in_channels={in_ch}")
                # 使用config创建，无需覆盖
                refiner_phys_channels = cfg.phys_channels
                refiner_n_wavelet_levels = int(getattr(cfg, 'n_wavelet_levels', 1))

    # A3: C链路冻结G和R的参数
    if freeze_G:
        print("🔒 Freezing Generator G (Chain Mode C)...")
        for param in G.parameters():
            param.requires_grad = False
        G.eval()
        if R is not None:
            print("🔒 Freezing Refiner R (Chain Mode C)...")
            for param in R.parameters():
                param.requires_grad = False
            R.eval()

    # 4. 优化器 (A3: 根据链路模式决定是否训练G/D/R)
    if train_G:
        # D链路：G和R一起训练（联合优化）
        trainable_params = list(filter(lambda p: p.requires_grad, G.parameters()))
        if R is not None and R.training:
            trainable_params += list(filter(lambda p: p.requires_grad, R.parameters()))
            print(f"✅ Optimizer will update G + R ({len(trainable_params)} parameter groups)")
        optim_G = torch.optim.Adam(trainable_params, lr=cfg.lr, betas=cfg.betas)
    else:
        optim_G = None  # A/B链路或C链路（冻结）不需要G优化器

    if use_gan and not freeze_G:  # D链路需要训练D
        optim_D = torch.optim.Adam(D.parameters(), lr=cfg.lr, betas=cfg.betas)
    else:
        optim_D = None  # A/B/C链路不需要D优化器

    optim_P = torch.optim.Adam(P.parameters(), lr=cfg.lr, betas=cfg.betas)

    # [RESUME] 可选断点续训：PWGAIN_RESUME=1 时从 joint_last.pth 恢复。
    # 默认不开启，原有"从 gain_pretrain_path(G_best.pth) 重新开始"的行为一字不变。
    start_epoch = 0
    if os.environ.get("PWGAIN_RESUME", "").strip() == "1":
        resume_path = os.path.join(cfg.output_dir, 'joint_last.pth')
        if os.path.exists(resume_path):
            _ck = torch.load(resume_path, map_location=device, weights_only=False)
            G.load_state_dict(_ck['model'])
            if D is not None and _ck.get('discriminator') is not None:
                D.load_state_dict(_ck['discriminator'])
            P.load_state_dict(_ck['predictor'])
            if R is not None and _ck.get('refiner') is not None:
                R.load_state_dict(_ck['refiner'])
            if _ck.get('normalizer') is not None:
                norm = _ck['normalizer']
            start_epoch = int(_ck.get('epoch', -1)) + 1
            print(f"🔁 Resume from {resume_path}: 已完成 {start_epoch} 个 epoch，"
                  f"从第 {start_epoch + 1} 个继续")
        else:
            print(f"ℹ️  PWGAIN_RESUME=1 但未找到 {resume_path}，按从头训练处理")

    # 学习率衰减：只对 G（含 R）和 P，D 不衰减（避免对抗失衡）
    def _make_scheduler(optim):
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optim, mode="min", factor=cfg.lr_factor,
            patience=cfg.lr_patience, min_lr=cfg.lr_min)

    sch_G = _make_scheduler(optim_G) if optim_G is not None else None
    sch_P = _make_scheduler(optim_P)

    # 5. 初始化训练日志
    history_path = os.path.join(cfg.output_dir, 'training_history.csv')
    # [RESUME] 续训时用追加模式，避免把已完成 epoch 的历史冲掉；从头训练仍用 'w'
    _resume_csv = (start_epoch > 0) and os.path.exists(history_path)
    csv_file = open(history_path, 'a' if _resume_csv else 'w', newline='')
    fieldnames = ['epoch', 'pred_mae', 'val_mae', 'val_completion', 'recon_loss', 'adv_loss', 'tv_loss', 'wave_loss', 'total_loss', 'learning_rate']
    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    if not _resume_csv:
        writer.writeheader()

    best_val_score = float('inf')
    patience_counter = 0  # 早停计数器
    val_mae = float('inf')  # 当前epoch的验证集MAE
    val_completion = float('nan')  # 当前epoch的验证集补全MAE（归一化）

    _resume_suffix = f"（从第 {start_epoch + 1} 个继续，共 {cfg.epochs} 个）" if start_epoch else ""
    print(f"\n🚀 Starting Joint Training for {cfg.epochs} epochs{_resume_suffix}...\n")

    # 6. 联合训练循环（续训时从 start_epoch 开始）
    for epoch in range(start_epoch, cfg.epochs):
        if use_gan:
            G.train() if not freeze_G else G.eval()  # A3: C链路保持eval
        if R is not None:
            # [FIX P2] 显式切换 R 的训练/评估模式（验证后 evaluate_on_test 会将其置为 eval）
            R.train() if train_G else R.eval()
        if optim_D is not None:
            D.train()
        P.train()

        epoch_pred_loss = 0
        epoch_recon_loss = 0
        epoch_adv_loss = 0
        epoch_tv_loss = 0
        epoch_wave_loss = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{cfg.epochs} [{chain_mode}]")

        # [性能剖析] 每 epoch 重置统计，unit=ms（step 级均值在 epoch 末打印）
        prof = _PROFILE_STEP
        prof_ms = {"data": 0.0, "mask": 0.0, "fwd": 0.0, "bwd": 0.0}
        prof_steps = 0
        _t_prev = time.perf_counter()

        for step, (hx, hm, hr, fx, fm, fr) in enumerate(pbar):
            if prof:
                _t0 = time.perf_counter()
                prof_ms["data"] += (_t0 - _t_prev) * 1000.0

            # [根治] 坏射线训练时也当缺失，与推理口径对齐。
            # raw 坏射线列 obs=1 但 V=0.0 占位，G/P 被监督成输出 0；推理时
            # export_data.py 把 hm/hx 坏射线列清零让 G 外推，分布不匹配 OOD。
            # [速度] 在 CPU 侧清零（数据搬 GPU 前完成，避免对 GPU 张量做原地修改）。
            for ray in BAD_RAYS:
                j = int(ray) + PAD_LEFT
                if 0 <= j < hx.shape[-1]:
                    hx[:, 0, :, :, j] = 0.0
                    hm[:, :, :, :, j] = 0.0
                    hr[:, :, :, :, j] = 0.0
                    fx[:, 0, :, :, j] = 0.0
                    fm[:, :, :, :, j] = 0.0
                    fr[:, :, :, :, j] = 0.0

            B, C, Tin, H, W = hx.shape
            target_t = Tin - 1

            # ==================== [混合 mask] 每帧独立随机 wedges + 原始缺失达标跳过 ====================
            # 每帧独立 seed，wedges 位置/形状逐帧不同（模拟随机扰动）；
            # 若某帧原始缺失率已达 drop_prob，该帧不加人工缺失。
            # [速度] 全程在 CPU 生成（与上一 batch 的 GPU 反向/更新重叠，避免
            # valid_mask_h[:,0].cpu() 的 GPU→CPU 同步把 GPU 卡住等待），最后一次性搬回 GPU。
            valid_mask_h_cpu = (hm * hr)[:, 0]  # [B,Tin,H,W]（CPU）
            art_mask_cpu = torch.zeros(B, Tin, H, W, dtype=torch.float32)
            for t in range(Tin):
                valid_t = valid_mask_h_cpu[:, t:t+1]  # [B,1,H,W]
                # 该帧 batch 平均原始缺失率
                orig_rate_mean = (1 - valid_t).float().mean()
                # 人工缺失率 = 目标总缺失率 - 平均原始缺失率（补差额）
                art_drop = max(0.0, cfg.drop_prob - orig_rate_mean.item())
                if art_drop < 0.01:
                    # 平均原始缺失已达标，该帧不加人工
                    continue
                art_t, _rates = generate_v2d_structural_missing_mask(
                    B, H, W, torch.device("cpu"), art_drop,
                    seed=cfg.random_seed + epoch * 100000 + step * B + t * 997,
                    valid_mask=valid_t)
                art_t = art_t * valid_t
                # 个体原始缺失已达标的样本，清零人工 mask
                orig_rate = (1 - valid_t).float().mean(dim=(1, 2, 3))  # [B]
                skip = (orig_rate >= cfg.drop_prob).float().view(B, 1, 1, 1)
                art_t = art_t * (1 - skip)
                art_mask_cpu[:, t] = art_t[:, 0]

            if prof:
                _t1 = time.perf_counter()
                prof_ms["mask"] += (_t1 - _t0) * 1000.0

            # ---- 数据一次性搬回 GPU ----
            hx, hm, hr = hx.to(device), hm.to(device), hr.to(device)
            fx, fm, fr = fx.to(device), fm.to(device), fr.to(device)
            valid_mask_h = (hm * hr)  # [B, C, Tin, H, W]（GPU，口径不变）
            # 一次性扩展 C 通道
            art_mask = art_mask_cpu.unsqueeze(1).expand(B, C, Tin, H, W).to(device)

            # 所有帧打人工缺失 + cue 填充（非观测区 hx 本身已是 0，乘 given 等价且安全）
            m_t = valid_mask_h * (1 - art_mask)
            given_all = hm * (1 - art_mask)
            xin = hx * given_all
            min_ = hm * (1 - art_mask)
            if train_G:
                z = torch.randn_like(xin)
                noise_scale = cfg.noise_scale
            else:
                z = torch.zeros_like(xin)
                noise_scale = 0.0
            cue, em = make_training_cue(xin, min_, hr, hm, target_t)
            if not getattr(cfg, "use_cue", True):
                cue = torch.zeros(B, 1, H, W, device=device, dtype=hx.dtype)
            xb = build_contextual_fusion(xin, em, cue, z, noise_scale)

            # ==================== 补全阶段 ====================
            if chain_mode == "A":
                # A链路：无补全，直接用缺失归零的数据
                v_completed = xin[:, 0:1, :, :, :]  # 只取V通道 [B, 1, Tin, H, W]
            elif chain_mode == "B":
                # [P1-2 FIX] B链路：使用统一的方位向线性插值函数
                missing_mask_b = (m_t[:, 0:1, :, :, :] < 0.5)  # [B, 1, Tin, H, W]
                v_completed = azimuth_linear_interpolation(xin[:, 0:1, :, :, :], missing_mask_b)
            else:
                # C/D链路：使用GAIN补全（整帧前向，与预训练 time_steps=10 一致）
                with torch.set_grad_enabled(train_G):
                    v_completed = G(xb, em)  # [B, 1, Tin, H, W]

                    # [方案A] Refiner 逐帧 refine（每帧都有人工缺失，与单帧口径一致）
                    if R is not None:
                        # [向下兼容] 准备 Refiner 专用的 cfg（可能需要降维/调整小波层数）
                        needs_override = (refiner_phys_channels != cfg.phys_channels or
                                          refiner_n_wavelet_levels != int(getattr(cfg, 'n_wavelet_levels', 1)))
                        if needs_override:
                            refiner_cfg = types.SimpleNamespace(**cfg.__dict__)
                            refiner_cfg.phys_channels = refiner_phys_channels
                            refiner_cfg.n_wavelet_levels = refiner_n_wavelet_levels
                        else:
                            refiner_cfg = cfg

                        # [速度] 把 Tin 帧合并到 batch 维一次性前向，消除逐帧 Python 循环
                        # 与 12 次独立 kernel 启动开销。Refiner 只用 GroupNorm/LayerNorm
                        # （无 BatchNorm），帧之间互不耦合，结果与逐帧完全一致。
                        Bn = B * Tin
                        v_batch = v_completed.permute(0, 2, 1, 3, 4).reshape(Bn, 1, H, W)
                        x_batch = xin[:, :refiner_phys_channels].permute(
                            0, 2, 1, 3, 4).reshape(Bn, refiner_phys_channels, 1, H, W)
                        given_batch = given_all.permute(0, 2, 1, 3, 4).reshape(Bn, C, H, W)
                        rel_batch = hr.permute(0, 2, 1, 3, 4).reshape(Bn, C, H, W)
                        valid_batch = valid_mask_h.permute(0, 2, 1, 3, 4).reshape(Bn, C, H, W)
                        with torch.set_grad_enabled(train_G):
                            v_refined = apply_refiner(
                                R, v_batch, x_batch, given_batch, rel_batch, valid_batch,
                                refiner_cfg, device)  # [Bn,1,H,W]
                        v_completed = v_refined.reshape(B, Tin, 1, H, W).permute(0, 2, 1, 3, 4)

            # ==================== [P0-1+P0-2 FIX] 完整的联合训练（仅D链路）====================
            # 核心改进：
            # 1. D使用逐帧2D调用：D(v_4d, hint_4d)，其中v和hint都是[B,1,H,W]
            # 2. 合并成一次backward：total = recon + adv + tv + pred_mae，让pred_mae能反传到G

            if use_gan and train_G and optim_D is not None and optim_G is not None:
                # ====== 第一步：更新判别器D（GAIN hint 口径，所有帧逐帧展平）======
                optim_D.zero_grad()

                # [方案A] 每帧都有孔，把 [B,1,Tin,H,W] 展平成 [B*Tin,1,H,W] 逐帧做 GAIN 对抗
                given_all_t = hm[:, 0:1] * (1.0 - art_mask[:, 0:1])   # [B,1,Tin,H,W]
                v_true_all_t = hx[:, 0:1]                              # [B,1,Tin,H,W]
                v_gain_all_t = v_completed[:, 0:1]                     # [B,1,Tin,H,W]
                valid_all_t = valid_mask_h[:, 0:1]                     # [B,1,Tin,H,W]
                Bn = B * Tin
                given_f = given_all_t.reshape(Bn, 1, H, W)
                v_true_f = v_true_all_t.reshape(Bn, 1, H, W)
                v_gain_f = v_gain_all_t.reshape(Bn, 1, H, W)
                valid_f = valid_all_t.reshape(Bn, 1, H, W)
                # GAIN 混合样本：观测处用真值、挖孔处用补全值
                v_hat_f = v_true_f * given_f + v_gain_f * (1.0 - given_f)
                # GAIN hint（随机提示，缺失处固定 0.5）给 D 提供"孔在哪"的信息；
                # 原实现把 valid_mask 当 hint、目标写成 (1-art)，D 拿不到孔位置，
                # 训练信号 ill-posed，对抗梯度基本是噪声。
                hint_f = generate_hint(given_f, getattr(cfg, 'hint_rate', 0.3))

                d_logits = D(v_hat_f.detach(), hint_f)
                d_loss = discriminator_loss(d_logits, given_f, valid_f)

                if prof:
                    _t2 = time.perf_counter()
                    prof_ms["fwd"] += (_t2 - _t1) * 1000.0

                d_loss.backward()
                torch.nn.utils.clip_grad_norm_(D.parameters(), cfg.grad_clip)
                optim_D.step()

                # ====== 第二步：联合更新G和P（一次backward，让pred_mae反传到G）======
                optim_G.zero_grad()
                optim_P.zero_grad()

                # G的重建损失（在所有帧的人工缺失区域）
                recon_loss = reconstruction_loss(v_completed,
                                                  hx[:, 0:1, :, :, :],
                                                  art_mask[:, 0:1, :, :, :],
                                                  valid_mask_h[:, 0:1, :, :, :])

                # G的对抗损失（欺骗D：让 D 在所有帧的人工缺失区输出"观测=1"）
                v_hat_for_g = v_true_f * given_f + v_gain_f * (1.0 - given_f)
                d_logits_g = D(v_hat_for_g, hint_f)
                adv_loss = generator_adv_loss(
                    d_logits_g,
                    art_mask[:, 0:1].reshape(Bn, 1, H, W),
                    valid_f)

                # TV平滑损失
                tv = tv_loss(v_completed, art_mask[:, 0:1, :, :, :], valid_mask_h[:, 0:1, :, :, :])

                # [高频] target 帧孔内小波损失（默认关闭；只加在 D 链路联合更新里）
                wave = v_completed.new_zeros(())
                if cfg.joint_wavelet_weight > 0:
                    wave = target_wavelet_loss(
                        v_completed[:, :, target_t],
                        hx[:, 0:1, target_t],
                        (art_mask[:, 0:1, target_t] > 0.5).float()
                        * valid_mask_h[:, 0:1, target_t],
                        hf_only=cfg.joint_wavelet_hf_only)

                # 构建预测器输入（只用风速通道 V）
                # [口径] "recon" 用 G 整窗重建；"fill" 只把孔换成补全值、其余保持观测
                pred_v = select_pred_v_series(
                    v_completed, hx, art_mask, resolve_mode(cfg))
                pred_in = pred_v  # [B, 1, Tin, H, W]，"recon" 下会继续传递梯度到 G
                if getattr(cfg, "joint_detach_pred", False):
                    # w/o Joint（D 链路诊断口径）：补全损失仍更新 G/R，
                    # 但预测损失只训练 P，不向补全前端反传梯度。
                    pred_in = pred_in.detach()

                pred_in_p = pred_in.permute(0, 2, 1, 3, 4).contiguous()
                out_pred = P(pred_in_p)  # [B, Tout, 1, H, W]

                # [P1-1 FIX] 多步预测损失：对所有配置的步长都计算loss
                # [FIX] fx布局是[B,C,T,H,W]，时间在dim=2，必须在dim=2切+固定通道0
                # [FIX] 初值改成 out_pred 派生的零值以保留 grad_fn。torch.tensor(0.0)
                # 不带 grad：当整个 batch 的未来掩码 (fm*fr) 全 0（窗口落在隔离带或整帧
                # NaN 上）时，masked_prediction_loss 的 denominator==0 分支返回
                # pred.new_zeros(()) 同样无 grad，total_loss 退化为纯常数，
                # backward() 抛 "element 0 of tensors does not require grad"。
                # 改后最坏情况是该 batch 梯度全 0（等于跳过），不会再崩。
                pred_mae_total = out_pred.sum() * 0.0
                for pred_step in cfg.multi_step_predictions:
                    if pred_step <= out_pred.shape[1]:
                        # 正确切片：通道0(V) + 时间维pred_step-1:pred_step
                        tgt_step = fx[:, 0:1, pred_step-1:pred_step, :, :].permute(0, 2, 1, 3, 4)
                        mask_step = (fm * fr)[:, 0:1, pred_step-1:pred_step, :, :].permute(0, 2, 1, 3, 4)
                        pred_step_out = out_pred[:, pred_step-1:pred_step, :, :, :]
                        pred_mae_step = masked_prediction_loss(pred_step_out, tgt_step, mask_step)
                        pred_mae_total = pred_mae_total + pred_mae_step

                # 平均多步loss
                pred_mae = pred_mae_total / len(cfg.multi_step_predictions)

                # [P0-2 FIX] 关键：合并所有损失，一次backward！
                # 这样pred_mae的梯度可以同时流向G（通过v_completed）和P
                total_loss = (getattr(cfg, "joint_recon_weight", cfg.recon_weight) * recon_loss) + \
                             (getattr(cfg, "adv_weight", 0.1) * adv_loss) + \
                             (getattr(cfg, "tv_weight", 0.1) * tv) + \
                             (cfg.joint_wavelet_weight * wave) + \
                             (cfg.lambda_pred * pred_mae)

                assert torch.isfinite(total_loss).all(), "Fatal Error: Loss is NaN/Inf"
                total_loss.backward()

                # 分别裁剪并更新G和P（R 在 optim_G 里，必须一起裁剪，否则 R 的梯度
                # 不参与裁剪，长尾梯度会污染联合优化）
                torch.nn.utils.clip_grad_norm_(G.parameters(), cfg.grad_clip)
                if R is not None and R.training:
                    torch.nn.utils.clip_grad_norm_(R.parameters(), cfg.grad_clip)
                torch.nn.utils.clip_grad_norm_(P.parameters(), cfg.grad_clip)
                optim_G.step()  # G被recon+adv+tv+pred_mae共同更新 ✅
                optim_P.step()  # P只被pred_mae更新（其他项不经过P）✅

                recon_loss_val = recon_loss.detach()
                adv_loss_val = adv_loss.detach()
                tv_loss_val = tv.detach()
                wave_loss_val = wave.detach()

            else:
                # A/B/C链路：只有P的训练（无GAN）
                optim_P.zero_grad()

                # 构建预测器输入（只用风速通道 V）
                pred_v = select_pred_v_series(
                    v_completed, hx, art_mask, resolve_mode(cfg))
                pred_in = pred_v

                pred_in_p = pred_in.permute(0, 2, 1, 3, 4).contiguous()
                out_pred = P(pred_in_p)

                # 多步预测损失
                # [FIX] fx布局是[B,C,T,H,W]，时间在dim=2，必须在dim=2切+固定通道0
                # [FIX] 初值改成 out_pred 派生的零值以保留 grad_fn。torch.tensor(0.0)
                # 不带 grad：当整个 batch 的未来掩码 (fm*fr) 全 0（窗口落在隔离带或整帧
                # NaN 上）时，masked_prediction_loss 的 denominator==0 分支返回
                # pred.new_zeros(()) 同样无 grad，total_loss 退化为纯常数，
                # backward() 抛 "element 0 of tensors does not require grad"。
                # 改后最坏情况是该 batch 梯度全 0（等于跳过），不会再崩。
                pred_mae_total = out_pred.sum() * 0.0
                for pred_step in cfg.multi_step_predictions:
                    if pred_step <= out_pred.shape[1]:
                        # 正确切片：通道0(V) + 时间维pred_step-1:pred_step
                        tgt_step = fx[:, 0:1, pred_step-1:pred_step, :, :].permute(0, 2, 1, 3, 4)
                        mask_step = (fm * fr)[:, 0:1, pred_step-1:pred_step, :, :].permute(0, 2, 1, 3, 4)
                        pred_step_out = out_pred[:, pred_step-1:pred_step, :, :, :]
                        pred_mae_step = masked_prediction_loss(pred_step_out, tgt_step, mask_step)
                        pred_mae_total = pred_mae_total + pred_mae_step

                pred_mae = pred_mae_total / len(cfg.multi_step_predictions)
                total_loss = cfg.lambda_pred * pred_mae

                if prof:
                    _t2 = time.perf_counter()
                    prof_ms["fwd"] += (_t2 - _t1) * 1000.0

                assert torch.isfinite(total_loss).all(), "Fatal Error: Loss is NaN/Inf"
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(P.parameters(), cfg.grad_clip)
                optim_P.step()

                recon_loss_val = torch.tensor(0.0, device=device)
                adv_loss_val = torch.tensor(0.0, device=device)
                tv_loss_val = torch.tensor(0.0, device=device)
                wave_loss_val = torch.tensor(0.0, device=device)

            if prof:
                _t3 = time.perf_counter()
                prof_ms["bwd"] += (_t3 - _t2) * 1000.0
                prof_steps += 1
                _t_prev = _t3
                if prof_steps % 200 == 0:
                    _tot = sum(prof_ms.values())
                    pbar.write(
                        f"[PROFILE] step {prof_steps}: "
                        f"data {prof_ms['data'] / prof_steps:6.1f}ms | "
                        f"mask {prof_ms['mask'] / prof_steps:6.1f}ms | "
                        f"fwd {prof_ms['fwd'] / prof_steps:6.1f}ms | "
                        f"bwd {prof_ms['bwd'] / prof_steps:6.1f}ms | "
                        f"每步 {_tot / prof_steps:6.1f}ms")

            epoch_pred_loss += pred_mae.item()
            epoch_recon_loss += recon_loss_val.item()
            epoch_adv_loss += adv_loss_val.item()
            epoch_tv_loss += tv_loss_val.item()
            epoch_wave_loss += wave_loss_val.item()
            pbar.set_postfix({
                'P_MAE': f'{pred_mae.item():.4f}',
                'Recon': f'{recon_loss_val.item():.4f}' if use_gan else 'N/A',
                'Adv': f'{adv_loss_val.item():.4f}' if use_gan else 'N/A',
                'TV': f'{tv_loss_val.item():.4f}' if use_gan else 'N/A',
                'Wave': f'{wave_loss_val.item():.4f}' if use_gan else 'N/A'
            })

        if prof and prof_steps > 0:
            _per = sum(prof_ms.values()) / prof_steps
            print(f"\n[PROFILE] Epoch {epoch + 1} 完成：{prof_steps} 步，平均每步 {_per:.1f} ms")
            print(f"  data  {prof_ms['data'] / prof_steps:7.1f} ms/step ({100 * prof_ms['data'] / prof_steps / _per:5.1f}%)  # 等待/加载下一个 batch")
            print(f"  mask  {prof_ms['mask'] / prof_steps:7.1f} ms/step ({100 * prof_ms['mask'] / prof_steps / _per:5.1f}%)  # 坏射线清零 + 掩码生成 (CPU)")
            print(f"  fwd   {prof_ms['fwd'] / prof_steps:7.1f} ms/step ({100 * prof_ms['fwd'] / prof_steps / _per:5.1f}%)  # GPU 前向")
            print(f"  bwd   {prof_ms['bwd'] / prof_steps:7.1f} ms/step ({100 * prof_ms['bwd'] / prof_steps / _per:5.1f}%)  # GPU 反向+更新")
            print(f"  CPU 侧合计 (data+mask) = {prof_ms['data'] / prof_steps + prof_ms['mask'] / prof_steps:.1f} ms/step | "
                  f"GPU 侧合计 (fwd+bwd) = {prof_ms['fwd'] / prof_steps + prof_ms['bwd'] / prof_steps:.1f} ms/step")

        # --- Epoch 结束处理 ---
        avg_pred_loss = epoch_pred_loss / max(len(train_loader), 1)
        avg_recon_loss = epoch_recon_loss / max(len(train_loader), 1)
        avg_adv_loss = epoch_adv_loss / max(len(train_loader), 1)
        avg_tv_loss = epoch_tv_loss / max(len(train_loader), 1)
        avg_wave_loss = epoch_wave_loss / max(len(train_loader), 1)
        current_lr = optim_P.param_groups[0]['lr']  # 使用P的lr（P总是训练的）

        # 选最佳 / 衰减 / 早停都在"验证后"统一进行，计数单位是"验证次数"，
        # 这样衰减（lr_patience）一定早于早停（early_stopping_patience），
        # 给降低后的学习率留出改善窗口，而不是还没衰减就被早停。
        is_best = False
        stop_now = False
        do_val = val_loader is not None and \
            (epoch + 1) % cfg.eval_val_epochs == 0

        if do_val:
            _, val_mae, val_completion = evaluate_on_test(
                G, P, R, refiner_phys_channels, refiner_n_wavelet_levels,
                val_loader, norm, cfg, device, chain_mode=chain_mode,
                return_completion=True, split="val"
            )
            lam_rec = float(getattr(cfg, "lambda_val_recon", 1.0))
            val_score = val_mae + lam_rec * val_completion
            print(f"  Val P_MAE: {val_mae:.6f} | Val C_MAE(norm): "
                  f"{val_completion:.6f} | Score: {val_score:.6f} "
                  f"(Best: {best_val_score:.6f})")
            is_best = val_score < best_val_score
            if is_best:
                best_val_score = val_score
                patience_counter = 0
            else:
                patience_counter += 1
            # 学习率衰减（按验证次数，内部计数）
            if sch_G is not None:
                sch_G.step(val_score)
            sch_P.step(val_mae)
            if patience_counter >= cfg.early_stopping_patience:
                stop_now = True
        elif val_loader is None:
            # 无验证集：回退到训练 P_MAE
            is_best = avg_pred_loss < best_val_score
            if is_best:
                best_val_score = avg_pred_loss
                patience_counter = 0
            else:
                patience_counter += 1
            if patience_counter >= cfg.early_stopping_patience:
                stop_now = True

        # [FIX Part3] 写入训练日志放在验证之后，确保当轮及末轮/早停轮的 val_mae 立即写入 CSV，
        # 避免 Optuna BO 的 load_val_mae() 漏读最后一轮验证结果。
        writer.writerow({
            'epoch': epoch + 1,
            'pred_mae': f'{avg_pred_loss:.6f}',
            'val_mae': f'{val_mae:.6f}',
            'val_completion': f'{val_completion:.6f}',
            'recon_loss': f'{avg_recon_loss:.6f}',
            'adv_loss': f'{avg_adv_loss:.6f}',
            'tv_loss': f'{avg_tv_loss:.6f}',
            'wave_loss': f'{avg_wave_loss:.6f}',
            'total_loss': f'{cfg.lambda_pred * avg_pred_loss + getattr(cfg, "joint_recon_weight", cfg.recon_weight) * avg_recon_loss + getattr(cfg, "adv_weight", 0.1) * avg_adv_loss + getattr(cfg, "tv_weight", 0.1) * avg_tv_loss + cfg.joint_wavelet_weight * avg_wave_loss:.6f}',
            'learning_rate': f'{current_lr:.8f}'
        })
        csv_file.flush()

        is_last = (epoch == cfg.epochs - 1)
        # [P0-4 FIX] 保存粒度三档：best / last / 每 save_every_n_epochs 的周期 checkpoint，
        # 其余 epoch 不再写任何全量文件
        is_periodic = ((epoch + 1) % cfg.save_every_n_epochs == 0)
        # [RESUME] 每个 epoch 都覆盖写 joint_last.pth，作为断点续训的锚点
        save_checkpoint(epoch, G, D, P, R, norm, cfg, is_best=is_best, is_last=True,
                        save_epoch_ckpt=is_periodic and not is_best)

        print(f"Epoch {epoch+1}/{cfg.epochs} [{chain_mode}] - Train P_MAE: {avg_pred_loss:.6f} | Val P_MAE: {val_mae:.6f} | Val C_MAE: {val_completion:.6f} (Best score: {best_val_score:.6f})")
        if use_gan and train_G:
            print(f"  Recon Loss: {avg_recon_loss:.6f}, Adv Loss: {avg_adv_loss:.6f}")

        # 早停检查
        if stop_now:
            print(f"\n⏹️  Early stopping triggered after {epoch+1} epochs "
                  f"(patience: {cfg.early_stopping_patience} 次验证)")
            break

    # 7. 关闭日志文件
    csv_file.close()

    # 8. 生成训练曲线图
    print("\n📊 Generating training curves...")
    plot_training_curves(history_path, cfg.output_dir)

    # 9. 测试集评估已拆分到 test_joint.py
    print(f"\n💡 测试集评估请运行: python test_joint.py {chain_mode}")

    print(f"\n{'='*60}")
    print(f"✅ Training Completed!")
    print(f"   Best Model: {os.path.join(cfg.output_dir, 'joint_best.pth')}")
    print(f"   Training Log: {history_path}")
    print(f"   Output Directory: {cfg.output_dir}")
    print(f"{'='*60}\n")


def main():
    # 命令行仅负责选择链路模式，具体行为与输出目录统一由 Config 决定
    # 只取合法的链路模式参数，兼容 `python train_joint.py D` 与 `python main.py joint D`
    chain_mode = None
    for arg in sys.argv[1:]:
        if arg.upper() in Config.CHAIN_MODES:
            chain_mode = arg.upper()
    train_joint(chain_mode=chain_mode)


if __name__ == "__main__":
    main()