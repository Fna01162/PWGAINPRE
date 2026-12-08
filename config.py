# -*- coding: utf-8 -*-
"""
PWGAIN_PRE 项目全局配置文件 (精简版)

用法:
    python main.py joint      # 时间预测任务

链路模式 (chain_mode) 说明:
    "A" - 直接预测（无补全，缺失处归零）
    "B" - 线性插值补全 + 预测
    "C" - GAIN补全（冻结G）+ 预测
    "D" - 联合训练（Ours，G和P都训练）

链路模式是输出目录命名的唯一依据，统一由 Config 管理：
    Config()               -> 使用默认链路 D
    Config(chain_mode="C") -> 使用 C 链路
    cfg.set_chain_mode("B") -> 构造后切换（会重建输出目录）
"""

import os
import torch

from untils.circular_pad import set_circular_padding, set_topology


class Config:
    """项目全局配置 - 只保留核心可调参数"""

    # 合法链路模式（统一入口，避免各脚本各自解析）
    CHAIN_MODES = ("A", "B", "C", "D")
    DEFAULT_CHAIN_MODE = "D"

    def __init__(self, chain_mode=None):
        # ==================== 基础设置 ====================
        # 3-seed 重复实验可用 PWGAIN_SEED 覆盖；配合 PWGAIN_EXP_TAG 隔离不同 seed 的权重
        self.random_seed = int(os.environ.get("PWGAIN_SEED", "42"))
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # ==================== 链路模式 ====================
        self.chain_mode = self._validate_chain_mode(chain_mode)

        # ==================== 数据路径 ====================
        self.base_dir = os.path.dirname(os.path.abspath(__file__))  # 自动检测项目根目录
        # 数据集开关（环境变量驱动，与 PWGAIN_CIRCULAR 同一风格）：
        #   不设 / 空    → dataset/split_32      （3 天现役，280/82/83 帧）
        #   PWGAIN_DATASET=25d → dataset/split_32_25d（20230401~20230425 共 25 天扩容集）
        # 顺带切换训练超参（25 天窗口数约为 3 天的 10 倍，沿用原 lr/epochs 会过训）。
        # 输出目录也会带 _25d 后缀，旧实验目录一帧不动。
        self.dataset_tag = os.environ.get("PWGAIN_DATASET", "").strip().lower()
        if self.dataset_tag == "25d":
            self.data_dir = os.path.join(self.base_dir, "dataset/split_32_25d_byday")
        else:
            self.dataset_tag = ""            # 其余取值一律退回默认 3 天，避免拼错悄悄换数据集
            self.data_dir = os.path.join(self.base_dir, "dataset/split_32")
        # 消融/实验变体标签：后缀预训练与联合训练输出目录，避免变体互相覆盖主权重。
        # 例：PWGAIN_EXP_TAG=no_circ  → outputs_..._no_circ / joint_..._D_no_circ
        self.exp_tag = os.environ.get("PWGAIN_EXP_TAG", "").strip()
        self.train_npy = os.path.join(self.data_dir, "train.npy")
        self.val_npy = os.path.join(self.data_dir, "val.npy")
        self.test_npy = os.path.join(self.data_dir, "test.npy")

        # ==================== 数据参数 ====================
        self.phys_channels = 4              # 物理通道数 [V, R, AZ, EL]
        self.target_channel = 0             # 目标通道 (0=V速度场)
        self.normalize = "minmax"           # 归一化策略
        self.clip_percentile = 99.5        # 截断分位数（Normalizer 自动算 [0.5, 99.5]）
        self.missing_rate = 0.15            # 缺失比例 (GAIN训练)

        # ==================== 预训练（train.py GAIN+Refiner）参数 ====================
        # 10 帧窗口预训练：cue 需要窗口内其它帧作为上下文，time_steps=1 时 cue 恒为 0。
        # drop_prob 按评估口径为 0.30。
        self.time_steps = 10                # 预训练样本时间步（10帧窗口，cue 才有可用上下文）
        self.target_idx = 9                 # 预训练监督帧（窗口最后一帧）
        self.drop_prob = 0.30               # 结构缺失率（真实场景口径，与评估一致）
        # 消融开关：w/o Cue。关闭后 context cue 恒为 0，缺失区由随机噪声填充。
        self.use_cue = os.environ.get("PWGAIN_CUE", "1").strip().lower() not in ("0", "false", "no")
        # 消融开关：NAF 块（方向解耦 KGPM + SimpleGate）与 W 向轴向注意力。
        # 环境变量 PWGAIN_NAFBLOCK=0 / PWGAIN_AXIAL=0 可关，默认开启=现有全部权重口径。
        self.use_nafblock = os.environ.get("PWGAIN_NAFBLOCK", "1").strip().lower() not in ("0", "false", "no")
        self.use_axial_w = os.environ.get("PWGAIN_AXIAL", "1").strip().lower() not in ("0", "false", "no")
        # 更细消融：
        #   PWGAIN_SIMPLEGATE=0 → 只去 NAF 块里的 SimpleGate 门控（保留方向解耦卷积）
        #   PWGAIN_TOPO=0       → 只去预测器的方位周期卷积（拓扑感知），保留生成器 circular
        self.use_simplegate = os.environ.get("PWGAIN_SIMPLEGATE", "1").strip().lower() not in ("0", "false", "no")
        self.use_topology = os.environ.get("PWGAIN_TOPO", "1").strip().lower() not in ("0", "false", "no")
        self.noise_scale = 0.1              # 训练时缺失区噪声幅度
        self.hint_rate = 0.3                # 判别器 hint 概率
        self.use_refiner = os.environ.get("PWGAIN_REFINER", "1").strip().lower() not in ("0", "false", "no")
        self.use_wavelet = os.environ.get("PWGAIN_WAVELET", "1").strip().lower() not in ("0", "false", "no")
        # 消融开关：PSWR 瓶颈层的 KGPM。关闭后换成普通卷积 + ReLU 残差块。
        self.use_kgpm = os.environ.get("PWGAIN_KGPM", "1").strip().lower() not in ("0", "false", "no")
        # 消融开关：w/o Joint。仅用于保留 D 链路控制变量的诊断；论文主口径的
        # 两阶段分离应直接使用 C 链路（冻结补全网络后单独训练预测器）。
        self.joint_detach_pred = os.environ.get("PWGAIN_JOINT_DETACH", "0").strip().lower() in ("1", "true", "yes")
        self.use_physics = os.environ.get("PWGAIN_PHYSICS", "1").strip().lower() not in ("0", "false", "no")
        self.protect_bad_rays_refiner = True
        self.adv_weight = 0.1
        self.alpha = 10.0                   # GAN 重建权重系数
        self.recon_weight = 1.0
        self.azimuth_weight = 1.0
        self.aztv_weight = 0.02
        self.ring_weight = 0.01
        self.curv_weight = 0.0
        self.tv_weight = 0.1
        self.temp_weight = 0.0
        self.gradient_weight = 0.0
        self.lambda_physics = 0.1
        self.lambda_refine = 1.0
        self.lambda_wavelet = 0.5
        self.lr_g = 2e-4                     # 预训练生成器学习率
        self.lr_d = 5e-5                     # 预训练判别器学习率
        self.patience = 20                   # 预训练早停（按 epoch）
        self.save_interval = 50
        self.axial_num_pairs = 1
        self.axial_num_heads = 4
        # 预训练输出目录（独立于 joint 任务，避免覆盖原服务器预训练权重）
        self.pretrain_output_dir = os.path.join(
            self.base_dir,
            "outputs_single_v/outputs_PPNAF_AZI_34km_CIR_aztv0.02_h0.3_bot_wavelet_phy_0.1_retrain30"
        )
        if self.dataset_tag:
            self.pretrain_output_dir += f"_{self.dataset_tag}"
        if self.exp_tag:
            self.pretrain_output_dir += f"_{self.exp_tag}"

        # ==================== 时间窗口 ====================
        # [敏感性分析] 输入窗口长度 Tin 与预测步长列表可用环境变量覆盖，
        # 目录名自带 Tin/Tout 后缀，不同取值自动隔离，无需另设 exp_tag。
        self.input_steps = int(os.environ.get("PWGAIN_INPUT_STEPS", "36"))  # 输入历史长度 (Tin)
        # 多步预测列表：实测单层帧间隔 ≈8.9 分钟，按 9 分钟折算
        #   1帧≈9min, 3帧≈27min, 7帧≈1.05h, 13帧≈1.95h, 27帧≈4.05h, 40帧≈6.00h
        # 前两档提供近期退化曲线，后四档对齐 1h/2h/4h/6h。
        # 默认 9min/36min/1h/2h/3h/5.3h；预测步长敏感性分析用 PWGAIN_MULTI_STEP 覆盖。
        _multi_step = os.environ.get("PWGAIN_MULTI_STEP", "1,4,7,14,21,36")
        self.multi_step_predictions = [int(x.strip()) for x in _multi_step.split(",") if x.strip()]
        self.pred_steps = max(self.multi_step_predictions)  # 预测未来长度 (Tout) = max(multi_step_predictions)

        # ==================== 训练超参数 ====================
        self.epochs = 100
        self.batch_size = int(os.environ.get("PWGAIN_BATCH_SIZE", "4"))
        self.num_workers = 4
        self.lr = 2e-4                       # 统一学习率 (G/D/P)
        self.betas = (0.5, 0.999)
        # 25 天扩容集：窗口 2695（batch 4 → 约 674 步/epoch），是 3 天的 10 倍。
        # 目标总步数 ≈ 2 万步（旧配置 270 窗口 × 100 epoch ≈ 6,700 步）的 3 倍，
        # 即 30 epoch；同时按"微调"把 lr 从 2e-4 降到 1e-4，避免冲掉 G_best 已学特征。
        if self.dataset_tag == "25d":
            self.epochs = 30
            self.lr = 1e-4
            # 25 天集：滑窗 = input_steps(10) + max(multi_step_predictions)(40) = 50 帧。
            # 空卡实测 15.5 GB 可用；pred_steps 从 120 降到 40 后预测头显存约剩 1/3，
            # batch 4 预计占 7 GB 上下，余量充足。
        self.grad_clip = 5.0

        # ==================== 损失权重 ====================
        # λ_pred 可用环境变量 PWGAIN_LAMBDA_PRED 覆盖（敏感性分析用；目录名自带 lp 后缀，
        # 不同 λ 自动隔离，无需再设 exp_tag）
        self.lambda_pred = float(os.environ.get("PWGAIN_LAMBDA_PRED", "0.1"))  # 预测损失权重
        self.recon_weight = 1.0            # 预训练重建权重 (train.py 里再乘 alpha)
        # 联合训练重建权重，可用 PWGAIN_JOINT_RECON_WEIGHT 覆盖（敏感性分析用；
        # 偏离默认值 10.0 时目录名自动追加 _rw{value}，避免覆盖默认权重）
        self.joint_recon_weight = float(os.environ.get("PWGAIN_JOINT_RECON_WEIGHT", "10.0"))
        self.lambda_val_recon = 1.0        # 选型时补全MAE权重 (score=pred+λ*completion)

        # ==================== 模型架构 (关键参数) ====================
        self.base_filter = 48               # UNet基础通道数
        self.hidden_channels = 64           # ConvLSTM隐藏通道
        self.num_layers = 2                 # ConvLSTM层数

        # ==================== Refiner 细化网络参数 ====================
        self.refiner_base_filter = 16       # Refiner 基础通道数
        self.n_wavelet_levels = 1           # 小波分解层数 (1层=4通道, 2层=7通道); 与预训练 G_best.pth 的 Refiner(13通道) 对齐
        # use_wavelet 已在“预训练参数”区由 PWGAIN_WAVELET 初始化，这里不能再次硬编码 True，
        # 否则 w/o Wavelet 消融会静默失效。
        self.refiner_max_delta = 0.30       # Refiner 残差最大幅度限制

        # ==================== 方位角循环填充（消融开关）====================
        # True  = W 方向 circular padding，现有全部权重的口径，默认；
        # False = W 方向改零填充，仅供 "w/o Circular Padding" 消融重训。
        # 也可不改文件、用环境变量覆盖：PWGAIN_CIRCULAR=0 python main.py train
        # 只改卷积填充方式、不改参数量，因此 True/False 训出的权重结构完全兼容；
        # 但推理时必须用与训练一致的开关，否则边界口径不匹配。
        self.use_circular_pad = (
            os.environ.get("PWGAIN_CIRCULAR", "1").strip().lower() not in ("0", "false", "no")
        )

        # ==================== 预训练模型路径 ====================
        self.gain_pretrain_path = os.path.join(
            self.base_dir,
            "outputs_single_v/outputs_PPNAF_AZI_34km_CIR_aztv0.02_h0.3_bot_wavelet_phy_0.1_retrain30"
        )
        if self.dataset_tag:
            self.gain_pretrain_path += f"_{self.dataset_tag}"
        if self.exp_tag:
            self.gain_pretrain_path += f"_{self.exp_tag}"
        self.gain_pretrain_path += "/G_best.pth"  # 预训练GAIN补全网络 (drop_prob=0.30 重训版, 30% 结构缺失口径) (空字符串=不加载)
        # 消融专用：允许复用某个变体的预训练补全权重（例如 w/o Joint 复用 Full 的 G_best，
        # 保证唯一变量是“是否联合训练”）。
        _gain_override = os.environ.get("PWGAIN_GAIN_PRETRAIN", "").strip()
        if _gain_override:
            self.gain_pretrain_path = _gain_override

        # C链路 Refiner 来源：优先复用 D 链路（联合训练）训好的 Refiner 权重。
        # 空字符串 = 自动使用同任务 D 链路的 joint_best.pth；可改为任意 checkpoint 路径。
        # 通道不匹配或加载不到时，C 链路跳过 Refiner（绝不使用随机初始化的冻结 Refiner）。
        self.refiner_pretrain_path = ""

        # ==================== 训练策略 ====================
        # 验证每 eval_val_epochs 个 epoch 跑一次，下面两个 patience 都按
        # "验证次数"计，且衰减 patience < 早停 patience，保证先衰减、后早停。
        self.eval_val_epochs = 5          # 每N个epoch在验证集评估一次
        self.early_stopping_patience = 5  # 连续5次验证不降才早停（≈25 epoch）
        self.save_every_n_epochs = 5
        # 学习率衰减（ReduceLROnPlateau，只对 G/P，D 不衰减）
        self.lr_factor = 0.5              # 衰减倍率
        self.lr_patience = 2              # 连续2次验证不降就衰减（≈10-15 epoch）
        self.lr_min = 1e-6                # 最小学习率

        # ==================== 动态路径设置 ====================
        self._setup_paths()

        # ==================== 把循环填充开关同步给卷积层 ====================
        # 模型层每次 forward 都读这个全局值，所以构造 Config 之后即可生效。
        set_circular_padding(self.use_circular_pad)
        set_topology(self.use_topology)
        from untils.NAF_Block import set_use_simplegate
        set_use_simplegate(self.use_simplegate)
        from untils.refiner import set_refiner_use_kgpm
        set_refiner_use_kgpm(self.use_kgpm)
        if not self.use_cue:
            print("[cfg] context cue 已关闭（缺失区退化为随机噪声填充）"
                  "—— 仅用于 w/o Cue 消融")
        if not self.use_wavelet:
            print("[cfg] PSWR 小波分解支路已关闭（Refiner 只做空间域残差细化）"
                  "—— 仅用于 w/o Wavelet 消融")
        if not self.use_kgpm:
            print("[cfg] PSWR 瓶颈 KGPM 已关闭（替换为普通卷积 + ReLU 残差块）"
                  "—— 仅用于 w/o KGPM 消融")
        if self.joint_detach_pred:
            print("[cfg] 预测损失已从补全前端 detach（G/R 不接收预测梯度）"
                  "—— 仅用于 w/o Joint 诊断")
        if not self.use_circular_pad:
            print("[cfg] 方位角 circular padding 已关闭（W 方向零填充）"
                  "—— 仅用于 w/o Circular Padding 消融，别拿它出正式结果")
        if not self.use_topology:
            print("[cfg] 预测器拓扑感知已关闭（方位周期卷积改零填充）"
                  "—— 仅用于 w/o 拓扑感知 消融")
        if not self.use_simplegate:
            print("[cfg] SimpleGate 已关闭（门控 x1*x2 → 相加 x1+x2）"
                  "—— 仅用于 w/o SimpleGate 消融")

    def _validate_chain_mode(self, chain_mode):
        """校验并规范化链路模式，未指定时使用默认值。"""
        if chain_mode is None or str(chain_mode).strip() == "":
            return self.DEFAULT_CHAIN_MODE
        mode = str(chain_mode).strip().upper()
        if mode not in self.CHAIN_MODES:
            raise ValueError(
                f"非法的链路模式: {chain_mode}（可选: {', '.join(self.CHAIN_MODES)}）"
            )
        return mode

    def set_chain_mode(self, chain_mode):
        """切换链路模式并重建依赖它的路径。"""
        self.chain_mode = self._validate_chain_mode(chain_mode)
        self._setup_paths()
        return self.chain_mode

    def _setup_paths(self):
        task_name = f"joint_pred_Tin{self.input_steps}_Tout{self.pred_steps}_lp{self.lambda_pred}_{self.chain_mode}"
        # 非默认数据集加后缀，保证旧的 joint_xxx_D 目录不被覆盖
        if getattr(self, "dataset_tag", ""):
            task_name += f"_{self.dataset_tag}"
        # 消融/实验变体同样隔离，避免覆盖主实验
        if getattr(self, "exp_tag", ""):
            task_name += f"_{self.exp_tag}"
        # 联合重建权重偏离默认值时加后缀，避免覆盖默认权重的结果（敏感性分析用）
        if getattr(self, "joint_recon_weight", 10.0) != 10.0:
            task_name += f"_rw{self.joint_recon_weight:g}"
        # 预测输入口径 fill 进目录名，保证不同口径不覆盖（与 run_sensitivity.output_dir 对齐）
        if os.environ.get("PWGAIN_PRED_INPUT", "").strip().lower() == "fill":
            task_name += "_vfill"
        # 小波高频损失权重进目录名，保证敏感性扫描不同取值不覆盖
        _wave = float(os.environ.get("PWGAIN_JOINT_WAVE", "0") or 0)
        if _wave > 0:
            task_name += f"_wv{_wave:g}"
            if os.environ.get("PWGAIN_JOINT_WAVE_HF", "1").strip().lower() not in ("0", "false", "no", "off"):
                task_name += "_hf"
        self.output_dir = os.path.join(self.base_dir, "outputs_single_v", task_name)
        self.model_path = os.path.join(self.output_dir, "joint_best.pth")
        os.makedirs(self.output_dir, exist_ok=True)

    def to_dict(self):
        """序列化全部实例属性（train.py 保存 ckpt 时内嵌 cfg 用）。"""
        return dict(self.__dict__)