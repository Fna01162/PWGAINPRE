# -*- coding: utf-8 -*-
"""补全对比实验的统一配置：路径、时间窗口、遮挡率、训练超参。

所有方法都在同一套固定扇区掩码下比较，保证公平。
"""
import os
import sys
import random
from pathlib import Path

import numpy as np
import torch

# 项目根目录（compare/common/cfg.py 的上两级）
ROOT = Path(__file__).resolve().parents[2]
COMPARE_DIR = Path(__file__).resolve().parents[1]

# 让 compare 下的脚本能 import 项目根目录的模块
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# 数据集切换开关，与项目根 config.py 的 PWGAIN_DATASET 同语义：
# 只有显式设成 25d 才切到 25 天扩集，其余一律退回原 split_32（默认分支不变）。
# OUT_DIR 同步分到 outputs/25d 子目录，避免新结果覆盖旧的 ckpt_*.pth / completed_*.npy。
_dataset_tag = os.environ.get("PWGAIN_DATASET", "").strip().lower()
if _dataset_tag == "25d":
    DATA_DIR = ROOT / "dataset" / "split_32_25d_byday"
    OUT_DIR = COMPARE_DIR / "outputs" / "25d"
else:
    DATA_DIR = ROOT / "dataset" / "split_32"
    OUT_DIR = COMPARE_DIR / "outputs"
MASK_DIR = OUT_DIR / "masks"
for _d in (OUT_DIR, MASK_DIR):
    _d.mkdir(parents=True, exist_ok=True)

TRAIN_NPY = DATA_DIR / "train.npy"
VAL_NPY = DATA_DIR / "val.npy"
TEST_NPY = DATA_DIR / "test.npy"

# 数据尺寸 / 通道
PHYS_CHANNELS = 4
TARGET_CHANNEL = 0
ORI_H, ORI_W = 85, 125
PAD_H, PAD_W = 91, 128
PAD_TOP, PAD_BOTTOM = 3, 3
PAD_LEFT, PAD_RIGHT = 1, 2
BAD_RAYS = [73, 74, 75]

# 时间窗口（与主程序 config.py 的 input_steps=12 对齐，统一 Ours 与 baseline 对比口径）
INPUT_STEPS = 12
# 预测未来长度 = max(MULTI_STEP_PREDICTIONS)（1 帧 ≈ 9 分钟）
PRED_STEPS = 36
# 多步预测目标（实测单层帧间隔 ≈ 8.9 分钟，按 9 分钟折算）：
#   1帧≈9min, 3帧≈27min, 7帧≈1.05h, 13帧≈1.95h, 27帧≈4.05h, 40帧≈6.00h
# 前两档提供近期退化曲线，后四档对齐 1h/2h/4h/6h。
MULTI_STEP_PREDICTIONS = [1, 4, 7, 14, 21, 36]  # 9min/36min/1h/2h/3h/5.3h
# 各步长对应的小时数（仅用于标签显示，1 帧 ≈ 9 分钟）
MULTI_STEP_HOURS = [0.15, 0.60, 1.05, 2.10, 3.15, 5.35]


def step_label(step_frame=None, step_h=None):
    """预测步长 → 可读标签（1 帧 ≈ 9 分钟）。

    <1h 显示分钟（9min / 27min），>=1h 取整小时（对齐 1h/2h/4h/6h）。
    传 step_frame（帧数）或 step_h（小时数）之一。
    """
    if step_h is None:
        step_h = step_frame * 9.0 / 60.0
    if step_h < 1.0:
        return f"{int(round(step_h * 60))}min"
    return f"{int(round(step_h))}h"
# 评估口径与主项目 train.py 对齐：
# 只遮挡窗口内最后一帧（预测前最新帧），对应 train.py 的 target_idx 语义
TARGET_FRAME = INPUT_STEPS - 1

# 遮挡率：主场景 30%，另做 10%/50% 扫描
MAIN_RATE = 0.30
RATES = [0.10, 0.30, 0.50]

# 遮挡类型：structural = 结构楔缺失（复现 train.py _pure_structural_mask，
# 真实场景口径）；sector = 原固定扇区（仅用于对照，已废弃为主口径）
MASK_TYPE = "mixed"   # sector=固定扇区 / structural=同位置全帧遮 / mixed=每帧独立随机wedges
# 结构缺失率 = 评估遮挡率（预训练 drop_prob 同值，训练=评估分布）
DROP_PROB = MAIN_RATE
# [FIX P1-2] 对比基线默认不附带本文创新的 Contextual Cue（默认 False，严格公平）；
# 如需做"基线也加 Cue"诊断对照，设环境变量 PWGAIN_BASELINE_CUE=1 即可。
USE_CUE = os.environ.get("PWGAIN_BASELINE_CUE", "0").strip().lower() not in ("0", "false", "no")

SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 训练超参（默认值；各深度方法见 METHOD_LR / TUNE_LR_GRID）
EPOCHS = 100   # 基线从零训练，需要更多 epoch；配合早停（patience=5）
BATCH_SIZE = 2
LR = 2e-4
# 非精调深度基线的推荐学习率（精调方法 SAITS/HESS 走 TUNE_LR_GRID 网格）。
# 原则：基线在相同 25d 数据集上用各自推荐 lr + 早停，不套统一参数。
METHOD_LR = {
    "brits": 1e-3,
    "biconvlstm": 1e-3,
    "cgan": 2e-4,
    "dsaunet": 2e-4,
    "gain": 2e-4,
}
# 核心对比基线（SAITS/HESS）lr 网格调优：每个 lr 独立训练 + 验证集早停，
# 取验证集 MSE 最优的那组（在当前 25d 数据集上各自调到天花板，保证公平）。
TUNE_LR_GRID = {
    "saits": [1e-3, 5e-4, 2e-4, 1e-4],
    "hess": [5e-4, 2e-4, 1e-4],
}
# 早停：连续 N 个 epoch 验证集补全 MSE 不降就停，并恢复 best
EARLY_STOP_PATIENCE = 5
# 早停用验证集窗口数（None=全量；限制可显著降低调优成本）
VAL_EVAL_LIMIT = 100
# 表格型时序方法（BRITS/SAITS）的局部补丁
PATCH = 16
PATCH_STRIDE = 8
PATCH_TRAIN_PER_WIN = 8
KNN_K = 8
# 端到端联合训练里预测损失的权重
LAMBDA_PRED = 0.1
# Ours 生成器基础通道（与主项目统一）
OURS_BASE_FILTER = 48
HIDDEN_CHANNELS = 64
# 其他训练参数（与主项目统一）
BETAS = (0.5, 0.999)
GRAD_CLIP = 1.0
RECON_WEIGHT = 10.0


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)