# -*- coding: utf-8 -*-
"""SL74 对原 PWGAIN 项目的薄适配层。

只替换：数据路径/原生网格、逐小时双扫描时间窗口、扇区padding与掩码、周期卷积/周期约束、几何坐标。
训练、联合训练、测试、compare 基线和六指标均直接调用原项目实现。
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

ORI_H, ORI_W = 167, 60
PAD_H, PAD_W = 168, 64
PAD_TOP, PAD_BOTTOM = 0, 1
PAD_LEFT, PAD_RIGHT = 0, 4
DATA_DIR = Path(os.environ.get("SL74_DATA_DIR", str(ADAPTER_DIR / "dataset" / "native_split")))
OUTPUT_DIR = Path(os.environ.get("SL74_OUTPUT_DIR", str(ADAPTER_DIR / "outputs_single_v")))
COMPARE_OUTPUT_DIR = Path(os.environ.get("SL74_COMPARE_OUTPUT_DIR", str(ADAPTER_DIR / "compare_outputs")))
os.environ["PWGAIN_CIRCULAR"] = "0"
_APPLIED = False


def pad_to(x, h=PAD_H, w=PAD_W):
    """原生扇区到网络尺寸的右/下边缘复制，不做360°首尾扩展。"""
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


def sector_interval(start, length, width=ORI_W):
    length = max(1, min(int(length), int(width)))
    start = min(max(int(start), 0), int(width) - length)
    return np.arange(start, start + length, dtype=np.int64)


def _patch_data():
    from untils import data
    data.ORI_H, data.ORI_W = ORI_H, ORI_W
    data.PAD_H, data.PAD_W = PAD_H, PAD_W
    data.PAD_TOP, data.PAD_BOTTOM = PAD_TOP, PAD_BOTTOM
    data.PAD_LEFT, data.PAD_RIGHT = PAD_LEFT, PAD_RIGHT
    data.BAD_RAYS = []
    # 原函数默认参数在定义时已绑定91×128/85×125，必须替换函数而非只改常量。
    data.pad_to = pad_to
    data.crop_to = crop_to
    data.random_wrap_interval = sector_interval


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

    def sector_pos(self, W, device, dtype):
        idx = (torch.arange(W, device=device, dtype=torch.long) - PAD_LEFT).clamp(0, ORI_W - 1)
        phase = torch.deg2rad(180.0 + idx.float() * (90.0 / max(ORI_W - 1, 1)))
        pos = torch.stack([torch.sin(phase), torch.cos(phase)], dim=-1)
        return self.pos_proj(pos.to(dtype))

    axial_attn.AxialWAttention2D._periodic_pos = sector_pos


def _patch_refiner():
    from untils import refiner
    refiner.ORI_H, refiner.ORI_W = ORI_H, ORI_W
    refiner.pad_to = pad_to

    def build_geometry_maps(device=None, dtype=torch.float32):
        if refiner._GEOMETRY_MAPS is None:
            grid_path = DATA_DIR / "grid.npz"
            if grid_path.exists():
                grid = np.load(grid_path)
                dist = grid["range_gate_m"].astype(np.float32)
                az_deg = grid["azimuth_deg"].astype(np.float32)
            else:
                dist = 9.0 + 18.0 * np.arange(ORI_H, dtype=np.float32)
                az_deg = np.linspace(180.0, 270.0, ORI_W, dtype=np.float32)
            dist_norm = dist / dist[-1]
            az_rad = np.deg2rad(az_deg)
            rmap = np.tile(dist_norm[:, None], (1, ORI_W))
            smap = np.tile(np.sin(az_rad)[None, :], (ORI_H, 1))
            cmap = np.tile(np.cos(az_rad)[None, :], (ORI_H, 1))
            refiner._GEOMETRY_MAPS = tuple(
                torch.from_numpy(pad_to(value[None])[0])
                for value in (rmap, smap, cmap)
            )
        return tuple(m.to(device=device, dtype=dtype) for m in refiner._GEOMETRY_MAPS)

    refiner._GEOMETRY_MAPS = None
    refiner.build_geometry_maps = build_geometry_maps


def _patch_physics():
    from untils import physics

    def sector_diff(x):
        x = physics._to_4d(x)
        d = x[..., 1:] - x[..., :-1]
        return torch.cat([d, d[..., -1:]], dim=-1)

    def boundary_context(reference, reliable_mask):
        reference = physics._to_4d(reference)
        reliable_mask = physics._to_4d(reliable_mask).float()
        if reference.shape[1] != 1:
            raise ValueError("physics 当前只处理单通道 V")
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

    physics._circular_diff_w = sector_diff
    physics._boundary_context = boundary_context


def _patch_wavelet():
    from untils import wavelet

    def sector_pad(x, pad_h=0, pad_w=1):
        if pad_h > 0:
            x = F.pad(x, (0, 0, pad_h, pad_h), mode="replicate")
        if pad_w > 0:
            x = F.pad(x, (0, pad_w), mode="replicate")
        return x

    wavelet._circular_pad_2d = sector_pad


from config import Config as OriginalConfig
from untils.circular_pad import set_circular_padding, set_topology


class SL74Config(OriginalConfig):
    """继承原配置；除路径、逐小时双扫描时间窗口和扇区周期口径外，不复制或重写训练超参数。"""

    def __init__(self, chain_mode=None):
        super().__init__(chain_mode=chain_mode)
        self.base_dir = str(ADAPTER_DIR)
        self.dataset_tag = "SL74"
        self.data_dir = str(DATA_DIR)
        self.train_npy = str(DATA_DIR / "train.npy")
        self.val_npy = str(DATA_DIR / "val.npy")
        self.test_npy = str(DATA_DIR / "test.npy")
        self.pretrain_output_dir = str(OUTPUT_DIR / "outputs_SL74_native_sector")
        if self.exp_tag:
            self.pretrain_output_dir += f"_{self.exp_tag}"
        self.gain_pretrain_path = str(Path(self.pretrain_output_dir) / "G_best.pth")
        # SL74 每小时有两圈 PPI（约 :42 与 :51），相邻两帧累计 1h。
        # 输入 10 帧 => 历史跨度 5h，对齐主雷达 36 帧 x 9min ≈ 5.25h。
        # 预测目标 2/4/8/12 帧，对应 1h/2h/4h/6h；不能写成 1/2/4/6 帧。
        self.frame_minutes = 30.0
        self.input_steps = 10
        self.time_steps = 10
        self.target_idx = 9
        self.multi_step_predictions = [2, 4, 8, 12]
        self.pred_steps = 12
        self.use_circular_pad = False
        self.use_topology = False
        self.aztv_weight = 0.0
        self.ring_weight = 0.0
        self.curv_weight = 0.0
        self.protect_bad_rays_refiner = False
        set_circular_padding(False)
        set_topology(False)
        if os.environ.get("SL74_SMOKE", "0") == "1":
            self.base_filter = 8
            self.hidden_channels = 8
            self.num_layers = 1
            self.multi_step_predictions = [1]
            self.batch_size = 1
            self.num_workers = 0
            self.epochs = 1
            self.patience = 1
            self.save_interval = 1
        self._setup_paths()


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
    cfg.OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg.MASK_DIR.mkdir(parents=True, exist_ok=True)

    # SL74 每小时约两圈 PPI（:42 与 :51），相邻两帧累计 1h：
    # 输入 10 帧（5h 历史跨度），预测 2/4/8/12 帧（1h/2h/4h/6h）。
    # 必须同时改真实的帧号，不能只改显示标签；否则窗口与 predictor 仍按旧帧数构建。
    frame_minutes = float(os.environ.get("SL74_FRAME_MINUTES", "30"))
    cfg.INPUT_STEPS = 10
    cfg.PRED_STEPS = 12
    cfg.MULTI_STEP_PREDICTIONS = [2, 4, 8, 12]
    cfg.TARGET_FRAME = cfg.INPUT_STEPS - 1
    cfg.MULTI_STEP_HOURS = [1.0, 2.0, 4.0, 6.0]

    def step_label(step_frame=None, step_h=None):
        if step_h is None:
            # SL74 每小时两帧；2 帧 = 1h，因此按 30min/帧显示
            step_h = step_frame * frame_minutes / 60.0
        if step_h < 1.0:
            return f"{int(round(step_h * 60))}min"
        return f"{int(round(step_h))}h"

    cfg.step_label = step_label
    from common import masks
    masks._wrap_cols = sector_interval

    def one_frame_sector(allowed, rate, rng):
        """原固定扇区目标，但只在真实扇区内部取连续区间，不回绕。"""
        h, w = allowed.shape
        ray_counts = allowed.sum(axis=0).astype(np.float64)
        total = float(ray_counts.sum())
        if total <= 0:
            return np.zeros((h, w), np.float32)
        target = float(rate) * total
        best, best_error = None, float("inf")
        for k in range(1, w + 1):
            cumulative = np.concatenate([[0.0], np.cumsum(ray_counts)])
            coverage = cumulative[k:] - cumulative[:-k]
            start = int(np.argmin(np.abs(coverage - target)))
            error = abs(float(coverage[start]) - target)
            if error < best_error:
                m = np.zeros((h, w), np.float32)
                m[:, start:start + k] = 1.0
                m *= allowed
                best, best_error = m, error
        return best

    masks._one_frame = one_frame_sector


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

    # 原训练/测试模块原样加载，仅把其 Config 工厂替换为 SL74Config。
    train = importlib.import_module("train")
    train_joint = importlib.import_module("train_joint")
    test = importlib.import_module("test")
    test_joint = importlib.import_module("test_joint")
    for module in (train, train_joint, test, test_joint):
        module.Config = SL74Config

    _patch_compare()
    ours_eval = importlib.import_module("run_ours_eval")
    ours_eval.Config = SL74Config
    _APPLIED = True
    print(f"[SL74适配] 原生={ORI_H}x{ORI_W} 网络={PAD_H}x{PAD_W} "
          f"数据={DATA_DIR} circular=False")


def run_original_main():
    apply_adapter()
    from main import main as original_main
    original_main()


def run_compare(module_name):
    apply_adapter()
    module = importlib.import_module(module_name)
    module.main()
