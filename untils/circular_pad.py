"""W 方向（方位角）circular padding，H/T 方向 zero padding 的卷积包装。

雷达 PPI 数据中：
  W 轴 = 方位角（0°~360° 周期性），需要 circular padding
  H 轴 = 距离门（近场~远场，非周期），保持 zero padding
  T 轴 = 时间步（T=1），保持 zero padding

消融开关
--------
模块级全局 `_USE_CIRCULAR_PAD` 控制 W 方向是否循环填充：
  True （默认）= W 循环填充，即现有全部权重的训练/推理口径；
  False        = W 也零填充，只用于 "w/o Circular Padding" 消融重训。
由 config.Config.__init__ 调用 set_circular_padding(cfg.use_circular_pad) 统一设置，
不要在别处随手改。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

_USE_CIRCULAR_PAD = True
_USE_TOPOLOGY = True


def set_circular_padding(enabled=True):
    """设置全局循环填充开关，返回当前值。"""
    global _USE_CIRCULAR_PAD
    _USE_CIRCULAR_PAD = bool(enabled)
    return _USE_CIRCULAR_PAD


def use_circular_padding():
    """当前是否使用 W 方向循环填充。"""
    return _USE_CIRCULAR_PAD


def set_topology(enabled=True):
    """设置预测器"拓扑感知"开关（只影响 predictor.py 的方位周期卷积）。

    与 set_circular_padding 独立：
      - use_circular_padding() 控制生成器 / Refiner / 判别器的 W 循环填充；
      - use_topology()        控制预测器 ConvLSTM 的 W 循环填充（方位角拓扑感知）。
    "w/o 拓扑感知"消融 = PWGAIN_TOPO=0，只关 predictor，保留生成器 circular。
    """
    global _USE_TOPOLOGY
    _USE_TOPOLOGY = bool(enabled)
    return _USE_TOPOLOGY


def use_topology():
    """预测器当前是否使用 W 方向循环填充（方位角拓扑感知）。"""
    return _USE_TOPOLOGY


class CircularWConv3d(nn.Module):
    """3D 卷积：W 维 circular，H/T 维 zero。适用于 kernel=3, padding=1。"""

    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, groups=1, bias=True):
        super().__init__()
        assert kernel_size == 3, "目前只支持 3x3x3 kernel"
        self.conv = nn.Conv3d(in_ch, out_ch, kernel_size, stride=stride,
                              padding=0, groups=groups, bias=bias)

    def forward(self, x):
        # x: (B, C, T, H, W)
        p = 1
        if use_circular_padding():
            # W 方向 circular
            x = torch.cat([x[..., -p:], x, x[..., :p]], dim=-1)
        else:
            # 消融：W 与 H/T 一样零填充
            x = F.pad(x, (p, p, 0, 0), mode="constant", value=0.0)
        # T、H 方向 zero（F.pad 维度顺序: W, H, T）
        x = F.pad(x, (0, 0, p, p, p, p), mode="constant", value=0.0)
        return self.conv(x)


class CircularWConv2d(nn.Module):
    """2D 卷积：W 维 circular，H 维 zero。适用于 Discriminator。"""

    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=True):
        super().__init__()
        self.p = padding
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride,
                              padding=0, bias=bias)

    def forward(self, x):
        # x: (B, C, H, W)
        p = self.p
        if p > 0:
            if use_circular_padding():
                x = torch.cat([x[..., -p:], x, x[..., :p]], dim=-1)
            else:
                x = F.pad(x, (p, p, 0, 0), mode="constant", value=0.0)
            x = F.pad(x, (0, 0, p, p), mode="constant", value=0.0)
        return self.conv(x)
