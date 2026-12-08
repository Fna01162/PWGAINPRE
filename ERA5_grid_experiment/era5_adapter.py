# -*- coding: utf-8 -*-
"""ERA5 规则网格风场的独立训练/评估适配层。

复用原 PWGAIN 模型与训练代码，但独立数据、normalizer、权重和输出。
输入 6 帧（约 5h 历史），预测 1/2/4/6h；缺失为逐帧矩形块+散点。
"""
import importlib
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ADAPTER_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = ADAPTER_DIR.parent
COMPARE_DIR = PROJECT_ROOT / "compare"
for _path in (PROJECT_ROOT, COMPARE_DIR):
    if str(_path) in sys.path:
        sys.path.remove(str(_path))
    sys.path.insert(0, str(_path))

ORI_H, ORI_W = 61, 61
PAD_H, PAD_W = 64, 64
PAD_TOP, PAD_BOTTOM = 0, 3
PAD_LEFT, PAD_RIGHT = 0, 3
DATA_DIR = Path(os.environ.get("ERA5_DATA_DIR", str(PROJECT_ROOT / "dataset" / "era5_split")))
OUTPUT_DIR = Path(os.environ.get("ERA5_OUTPUT_DIR", str(ADAPTER_DIR / "outputs_single_v")))
COMPARE_OUTPUT_DIR = Path(os.environ.get("ERA5_COMPARE_OUTPUT_DIR", str(ADAPTER_DIR / "compare_outputs")))
os.environ["PWGAIN_CIRCULAR"] = "0"
_APPLIED = False


def pad_to(x, h=PAD_H, w=PAD_W):
    """61×61 真实网格右/下复制到 64×64；指标只统计真实网格。"""
    if isinstance(x, torch.Tensor):
        H, W = x.shape[-2:]
        if H > h or W > w:
            raise ValueError(f"输入 {H}x{W} 超过网络网格 {h}x{w}")
        return F.pad(x, (0, w - W, 0, h - H), mode="replicate")
    arr = np.asarray(x)
    H, W = arr.shape[-2:]
    if H > h or W > w:
        raise ValueError(f"输入 {H}x{W} 超过网络网格 {h}x{w}")
    widths = [(0, 0)] * (arr.ndim - 2) + [(0, h - H), (0, w - W)]
    return np.pad(arr, widths, mode="edge")


def crop_to(x, h=ORI_H, w=ORI_W):
    return x[..., PAD_TOP:PAD_TOP + h, PAD_LEFT:PAD_LEFT + w]


def build_block_hole(obs, rng, mask_ratio, scatter_ratio=0.05):
    """在有效格点上生成矩形块+散点缺失，比例相对有效像素数。"""
    H, W = obs.shape
    valid = obs > 0.5
    n_valid = int(valid.sum())
    if n_valid == 0 or mask_ratio <= 0:
        return np.zeros((H, W), dtype=np.float32)
    target_n = max(1, int(round(n_valid * float(mask_ratio))))
    n_scatter = int(round(target_n * float(scatter_ratio)))
    n_block = target_n - n_scatter
    hole = np.zeros((H, W), dtype=np.float32)

    def count():
        return int(((hole > 0.5) & valid).sum())

    guard = 0
    while count() < n_block and guard < 64:
        guard += 1
        bh = min(H, max(2, int(round(rng.uniform(0.10, 0.28) * H))))
        bw = min(W, max(2, int(round(rng.uniform(0.10, 0.28) * W))))
        sh = int(rng.integers(0, max(1, H - bh + 1)))
        sw = int(rng.integers(0, max(1, W - bw + 1)))
        hole[sh:sh + bh, sw:sw + bw] = 1.0

    still = target_n - count()
    if still > 0:
        idx = np.flatnonzero(valid & (hole < 0.5))
        if idx.size:
            pick = rng.choice(idx, size=min(still, idx.size), replace=False)
            hole.reshape(-1)[pick] = 1.0
    # [FIX P0-3] 仅在真实有效格点上生成人工洞，防止无效格点混入补全评估分母
    return (hole * valid.astype(np.float32)).astype(np.float32)


def generate_era5_missing_mask(B, H, W, device, drop_prob, cfg=None,
                               valid_mask=None, seed=None):
    """替换雷达 mask 生成器，签名同时兼容预训练、联合训练和测试。"""
    if valid_mask is None:
        allowed = np.ones((B, H, W), dtype=np.float32)
    else:
        vm = valid_mask.detach().float().cpu().numpy()
        if vm.ndim == 5:
            vm = vm[:, 0, 0]
        elif vm.ndim == 4:
            vm = vm[:, 0]
        allowed = vm.astype(np.float32)

    crop = H >= PAD_TOP + ORI_H and W >= PAD_LEFT + ORI_W
    if crop:
        allowed_work = allowed[..., PAD_TOP:PAD_TOP + ORI_H, PAD_LEFT:PAD_LEFT + ORI_W]
    else:
        allowed_work = allowed
    gh, gw = allowed_work.shape[-2:]
    out_work = np.zeros((B, gh, gw), dtype=np.float32)
    rates = []
    base_seed = int(seed) if seed is not None else int(np.random.randint(0, 2**31 - 1))
    for b in range(B):
        rng = np.random.default_rng(base_seed + b)
        out_work[b] = build_block_hole(allowed_work[b], rng, drop_prob)
        rates.append(float(out_work[b].sum() / max(int((allowed_work[b] > 0.5).sum()), 1)))

    if crop:
        out = np.zeros((B, H, W), dtype=np.float32)
        out[..., PAD_TOP:PAD_TOP + ORI_H, PAD_LEFT:PAD_LEFT + ORI_W] = out_work
    else:
        out = out_work
    return torch.from_numpy(out[:, None]).float().to(device), rates


def _patch_data():
    from untils import data
    data.ORI_H, data.ORI_W = ORI_H, ORI_W
    data.PAD_H, data.PAD_W = PAD_H, PAD_W
    data.PAD_TOP, data.PAD_BOTTOM = PAD_TOP, PAD_BOTTOM
    data.PAD_LEFT, data.PAD_RIGHT = PAD_LEFT, PAD_RIGHT
    data.BAD_RAYS = []
    data.pad_to = pad_to
    data.crop_to = crop_to


def _patch_naf():
    from untils.NAF_Block import PPIAzimuthConv3D

    def forward(self, x):
        p = self.padding
        x = F.pad(x, (p, p, 0, 0, 0, 0), mode="constant", value=0.0)
        return self.conv(x)

    PPIAzimuthConv3D.forward = forward


def _patch_axial():
    from untils import axial_attn
    axial_attn.ORI_W = ORI_W
    axial_attn.PAD_LEFT = PAD_LEFT

    def grid_pos(self, W, device, dtype):
        idx = (torch.arange(W, device=device, dtype=torch.long) - PAD_LEFT).clamp(0, ORI_W - 1)
        coord = idx.float() / max(ORI_W - 1, 1)
        # 规则网格没有方位周期，使用单调坐标及二次项作为位置编码。
        pos = torch.stack([coord, coord * coord], dim=-1)
        return self.pos_proj(pos.to(dtype))

    axial_attn.AxialWAttention2D._periodic_pos = grid_pos


def _patch_refiner():
    from untils import refiner
    refiner.ORI_H, refiner.ORI_W = ORI_H, ORI_W
    refiner.pad_to = pad_to

    def build_geometry_maps(device=None, dtype=torch.float32):
        if refiner._GEOMETRY_MAPS is None:
            y = np.linspace(0.0, 1.0, ORI_H, dtype=np.float32)
            x = np.linspace(-1.0, 1.0, ORI_W, dtype=np.float32)
            ymap = np.tile(y[:, None], (1, ORI_W))
            xmap = np.tile(x[None, :], (ORI_H, 1))
            zmap = np.zeros((ORI_H, ORI_W), dtype=np.float32)
            refiner._GEOMETRY_MAPS = tuple(
                torch.from_numpy(pad_to(value[None])[0])
                for value in (ymap, xmap, zmap)
            )
        return tuple(m.to(device=device, dtype=dtype) for m in refiner._GEOMETRY_MAPS)

    refiner._GEOMETRY_MAPS = None
    refiner.build_geometry_maps = build_geometry_maps


def _patch_physics():
    from untils import physics

    def grid_diff(x):
        x = physics._to_4d(x)
        d = x[..., 1:] - x[..., :-1]
        return torch.cat([d, d[..., -1:]], dim=-1)

    def boundary_context(reference, reliable_mask):
        reference = physics._to_4d(reference)
        reliable_mask = physics._to_4d(reliable_mask).float()
        left_v = F.pad(reference[..., :-1], (1, 0, 0, 0), mode="replicate")
        right_v = F.pad(reference[..., 1:], (0, 1, 0, 0), mode="replicate")
        left_m = F.pad(reliable_mask[..., :-1], (1, 0, 0, 0), mode="replicate")
        right_m = F.pad(reliable_mask[..., 1:], (0, 1, 0, 0), mode="replicate")
        up_v = F.pad(reference[..., :-1, :], (0, 0, 1, 0), mode="replicate")
        down_v = F.pad(reference[..., 1:, :], (0, 0, 0, 1), mode="replicate")
        up_m = F.pad(reliable_mask[..., :-1, :], (0, 0, 1, 0), mode="replicate")
        down_m = F.pad(reliable_mask[..., 1:, :], (0, 0, 0, 1), mode="replicate")
        candidates_v = torch.stack([reference, left_v, right_v, up_v, down_v], dim=1)
        candidates_m = torch.stack([reliable_mask, left_m, right_m, up_m, down_m], dim=1)
        weights = candidates_m / (candidates_m.sum(dim=1, keepdim=True) + 1e-8)
        return (candidates_v * weights).sum(dim=1), candidates_m.max(dim=1).values

    physics._circular_diff_w = grid_diff
    physics._boundary_context = boundary_context


def _patch_wavelet():
    from untils import wavelet

    def grid_pad(x, pad_h=0, pad_w=1):
        if pad_h > 0:
            x = F.pad(x, (0, 0, pad_h, pad_h), mode="replicate")
        if pad_w > 0:
            x = F.pad(x, (0, pad_w), mode="replicate")
        return x

    wavelet._circular_pad_2d = grid_pad


def _patch_masks():
    """让 Ours 训练/测试及 compare 共用逐帧矩形块+散点缺失。"""
    import train
    import train_joint
    import test_joint
    train.generate_pure_structural_missing_mask = generate_era5_missing_mask
    train_joint.generate_v2d_structural_missing_mask = generate_era5_missing_mask
    test_joint.generate_v2d_structural_missing_mask = generate_era5_missing_mask

    from common import masks

    def window_blocks(valid_window, rate, seed, target_frame=None):
        T, H, W = valid_window.shape
        art = np.zeros((T, H, W), dtype=np.float32)
        for t in range(T):
            valid_t = (valid_window[t] > 0.5).astype(np.float32)
            orig_miss = valid_t.size - valid_t.sum()
            need_art = rate * valid_t.size - orig_miss
            if need_art < 1.0:
                continue
            art_drop = min(float(need_art / max(valid_t.sum(), 1)), 0.95)
            # [FIX P0-3] 帧种子公式统一为 seed + t * 997，与 test_joint.generate_fixed_test_mask 严格一致
            art[t] = build_block_hole(
                valid_t, np.random.default_rng(int(seed + t * 997)), art_drop)
        return art

    masks.window_mixed_structural = window_blocks
    masks.window_train_structural = window_blocks


from config import Config as OriginalConfig
from untils.circular_pad import set_circular_padding, set_topology


class ERA5Config(OriginalConfig):
    def _setup_paths(self):
        # [FIX P0-3] 防止 super().__init__() 在主仓库 outputs_single_v/ 下创建空的幽灵目录
        if not getattr(self, "_era5_ready", False):
            return
        super()._setup_paths()

    def __init__(self, chain_mode=None):
        self._era5_ready = False
        super().__init__(chain_mode=chain_mode)
        self._era5_ready = True
        self.base_dir = str(ADAPTER_DIR)
        self.dataset_tag = "ERA5"
        self.data_dir = str(DATA_DIR)
        self.train_npy = str(DATA_DIR / "train.npy")
        self.val_npy = str(DATA_DIR / "val.npy")
        self.test_npy = str(DATA_DIR / "test.npy")
        self.pretrain_output_dir = str(OUTPUT_DIR / "outputs_ERA5_grid_blocks")
        if self.exp_tag:
            self.pretrain_output_dir += f"_{self.exp_tag}"
        self.gain_pretrain_path = str(Path(self.pretrain_output_dir) / "G_best.pth")
        _gain_override = os.environ.get("PWGAIN_GAIN_PRETRAIN", "").strip()
        if _gain_override:
            self.gain_pretrain_path = _gain_override
        self.frame_minutes = 60.0
        self.input_steps = 6
        self.time_steps = 6
        self.target_idx = 5
        self.multi_step_predictions = [1, 2, 4, 6]
        self.pred_steps = 6
        self.epochs = 30
        self.lr = 1e-4
        self.use_circular_pad = False
        self.use_topology = False
        self.aztv_weight = 0.0
        self.ring_weight = 0.0
        self.curv_weight = 0.0
        self.protect_bad_rays_refiner = False
        set_circular_padding(False)
        set_topology(False)
        if os.environ.get("ERA5_SMOKE", "0") == "1":
            self.base_filter = 8
            self.hidden_channels = 8
            self.num_layers = 1
            self.batch_size = 1
            self.num_workers = 0
            self.epochs = 1
            self.patience = 1
            self.save_interval = 1
        self._setup_paths()
        # OriginalConfig 固定写 base_dir/outputs_single_v；这里把 joint 也重定向到
        # ERA5_OUTPUT_DIR，保证冒烟与正式实验、不同数据集之间完全不混权重。
        self.output_dir = str(OUTPUT_DIR / Path(self.output_dir).name)
        self.model_path = str(Path(self.output_dir) / "joint_best.pth")
        os.makedirs(self.output_dir, exist_ok=True)


def _patch_compare():
    from common import cfg
    cfg.DATA_DIR = DATA_DIR
    cfg.OUT_DIR = COMPARE_OUTPUT_DIR
    cfg.MASK_DIR = COMPARE_OUTPUT_DIR / "masks"
    cfg.TRAIN_NPY = DATA_DIR / "train.npy"
    cfg.VAL_NPY = DATA_DIR / "val.npy"
    cfg.TEST_NPY = DATA_DIR / "test.npy"
    cfg.ORI_H, cfg.ORI_W = ORI_H, ORI_W
    cfg.PAD_H, cfg.PAD_W = PAD_H, PAD_W
    cfg.PAD_TOP, cfg.PAD_BOTTOM = PAD_TOP, PAD_BOTTOM
    cfg.PAD_LEFT, cfg.PAD_RIGHT = PAD_LEFT, PAD_RIGHT
    cfg.BAD_RAYS = []
    cfg.MASK_TYPE = "mixed"
    cfg.INPUT_STEPS = 6
    cfg.PRED_STEPS = 6
    cfg.MULTI_STEP_PREDICTIONS = [1, 2, 4, 6]
    cfg.TARGET_FRAME = 5
    cfg.MULTI_STEP_HOURS = [1.0, 2.0, 4.0, 6.0]
    cfg.OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg.MASK_DIR.mkdir(parents=True, exist_ok=True)

    def step_label(step_frame=None, step_h=None):
        if step_h is None:
            step_h = float(step_frame)
        return f"{int(round(step_h))}h"

    cfg.step_label = step_label


def apply_adapter():
    global _APPLIED
    if _APPLIED:
        return
    _patch_data()
    _patch_naf()
    _patch_axial()
    _patch_refiner()
    _patch_physics()
    _patch_wavelet()
    set_circular_padding(False)
    set_topology(False)

    train = importlib.import_module("train")
    train_joint = importlib.import_module("train_joint")
    test = importlib.import_module("test")
    test_joint = importlib.import_module("test_joint")
    for module in (train, train_joint, test, test_joint):
        module.Config = ERA5Config
    _patch_masks()
    _patch_compare()
    ours_eval = importlib.import_module("run_ours_eval")
    ours_eval.Config = ERA5Config
    _APPLIED = True
    print(f"[ERA5适配] 原生={ORI_H}x{ORI_W} 网络={PAD_H}x{PAD_W} "
          f"数据={DATA_DIR} circular=False mask=blocks+scatter")


def run_original_main():
    apply_adapter()
    from main import main as original_main
    original_main()


def run_compare(module_name):
    apply_adapter()
    module = importlib.import_module(module_name)
    module.main()
