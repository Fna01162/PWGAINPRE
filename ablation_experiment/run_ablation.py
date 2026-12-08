# -*- coding: utf-8 -*-
"""PWGAIN 四项消融实验的统一运行入口。

变体：
  full       : 完整模型（GAIN + Cue + PSWR(Wavelet+KGPM) + D 联合训练）
  woCue      : 关闭 context cue，缺失区退化为随机噪声填充
  woWavelet  : 关闭 PSWR 的 Haar 小波支路，只做空间域残差细化
  woKGPM     : PSWR 瓶颈 KGPM → 普通卷积 + ReLU 残差块
  woJoint    : 冻结完整预训练补全网络，单独训练预测器（C 链路两阶段）

脚本只调用现有 main.py，不复制训练代码。所有变体使用同一数据、seed、
epoch 预算和遮挡率，唯一变量是上述开关。
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

VARIANTS = {
    "baseline": {
        "tag": "abl_baseline",
        "label": "Baseline",
        "env": {
            "PWGAIN_CUE": "0",
            "PWGAIN_REFINER": "0",
            "PWGAIN_WAVELET": "0",
            "PWGAIN_KGPM": "0",
            "PWGAIN_NAFBLOCK": "0",
            "PWGAIN_AXIAL": "0",
            "PWGAIN_JOINT_WAVE": "0",
        },
        "chain": "C",
        "pretrain": True,
    },
    "full": {
        "tag": "abl_full",
        "label": "Full Model",
        "env": {},
        "chain": "D",
        "pretrain": True,
    },
    "woCue": {
        "tag": "abl_woCue",
        "label": "w/o Cue",
        "env": {"PWGAIN_CUE": "0"},
        "chain": "D",
        "pretrain": True,
    },
    "woWavelet": {
        "tag": "abl_woWavelet",
        "label": "w/o Wavelet",
        "env": {"PWGAIN_WAVELET": "0", "PWGAIN_JOINT_WAVE": "0"},
        "chain": "D",
        "pretrain": True,
    },
    "woKGPM": {
        "tag": "abl_woKGPM",
        "label": "w/o KGPM",
        "env": {"PWGAIN_KGPM": "0"},
        "chain": "D",
        "pretrain": True,
    },
    "woJoint": {
        "tag": "abl_woJoint",
        "label": "w/o Joint",
        "env": {},
        "chain": "C",
        "pretrain": False,
    },
}

BASE_ENV = {
    "PYTHONUTF8": "1",
    "PYTHONIOENCODING": "utf-8",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "PWGAIN_PRED_INPUT": "fill",
    "PWGAIN_LAMBDA_PRED": "0.1",
    "PWGAIN_JOINT_RECON_WEIGHT": "10.0",
    "PWGAIN_JOINT_WAVE": "0.1",
    "PWGAIN_JOINT_WAVE_HF": "1",
    "PWGAIN_CUE": "1",
    "PWGAIN_REFINER": "1",
    "PWGAIN_WAVELET": "1",
    "PWGAIN_KGPM": "1",
    "PWGAIN_JOINT_DETACH": "0",
    "PWGAIN_CIRCULAR": "1",
    "PWGAIN_NAFBLOCK": "1",
    "PWGAIN_AXIAL": "1",
}

CLEAN_ENV = (
    "PWGAIN_CUE", "PWGAIN_REFINER", "PWGAIN_WAVELET", "PWGAIN_KGPM", "PWGAIN_JOINT_DETACH",
    "PWGAIN_NAFBLOCK", "PWGAIN_AXIAL",
    "PWGAIN_EXP_TAG", "PWGAIN_GAIN_PRETRAIN", "PWGAIN_DATASET", "PWGAIN_JOINT_CKPT",
    "PWGAIN_JOINT_WAVE", "PWGAIN_JOINT_WAVE_HF", "PWGAIN_PRED_INPUT",
    "PWGAIN_LAMBDA_PRED", "PWGAIN_JOINT_RECON_WEIGHT",
    "PWGAIN_INPUT_STEPS", "PWGAIN_BATCH_SIZE",
    "ERA5_SMOKE", "ERA5_OUTPUT_DIR", "ERA5_COMPARE_OUTPUT_DIR",
)


def build_env(variant, dataset, gain_pretrain=None,
              lambda_pred=0.1, recon_weight=10.0, wave_weight=0.1):
    env = os.environ.copy()
    for key in CLEAN_ENV:
        env.pop(key, None)
    env.update(BASE_ENV)
    env["PWGAIN_LAMBDA_PRED"] = f"{float(lambda_pred):g}"
    env["PWGAIN_JOINT_RECON_WEIGHT"] = f"{float(recon_weight):g}"
    env["PWGAIN_JOINT_WAVE"] = f"{float(wave_weight):g}"
    if dataset == "25d":
        env["PWGAIN_DATASET"] = "25d"
        # [UNIFY Tin=12] NCRW 全项目统一固定 Tin=12, batch_size=2（ERA5 保持自有 Tin=6）
        env["PWGAIN_INPUT_STEPS"] = "12"
        env["PWGAIN_BATCH_SIZE"] = "2"
    env["PWGAIN_EXP_TAG"] = VARIANTS[variant]["tag"]
    env.update(VARIANTS[variant]["env"])
    if gain_pretrain:
        env["PWGAIN_GAIN_PRETRAIN"] = str(gain_pretrain)
    return env


def entry_script(dataset):
    if dataset == "era5":
        return ROOT / "ERA5_grid_experiment" / "main.py"
    return ROOT / "main.py"


def pretrain_dir(dataset, tag):
    if dataset == "era5":
        return ROOT / "ERA5_grid_experiment" / "outputs_single_v" / f"outputs_ERA5_grid_blocks_{tag}"
    return ROOT / "outputs_single_v" / (
        "outputs_PPNAF_AZI_34km_CIR_aztv0.02_h0.3_bot_wavelet_phy_0.1_retrain30_25d_" + tag
    )


def joint_dir(dataset, tag, chain, use_wave,
              lambda_pred=0.1, recon_weight=10.0, wave_weight=0.1):
    dataset_tag = "ERA5" if dataset == "era5" else "25d"
    tin = 12 if dataset == "25d" else 6
    tout = 36 if dataset == "25d" else 6
    lp = float(lambda_pred)
    rw = float(recon_weight)
    wv = float(wave_weight)
    name = f"joint_pred_Tin{tin}_Tout{tout}_lp{lp}_{chain}_{dataset_tag}_{tag}"
    if rw != 10.0:
        name += f"_rw{rw:g}"
    name += "_vfill"
    if use_wave and wv > 0:
        name += f"_wv{wv:g}_hf"
    return ROOT / ("ERA5_grid_experiment/outputs_single_v" if dataset == "era5" else "outputs_single_v") / name


def full_checkpoint(dataset):
    return pretrain_dir(dataset, VARIANTS["full"]["tag"]) / "G_best.pth"


def skipped_if_exists(stage, dataset, variant, force,
                      lambda_pred=0.1, recon_weight=10.0, wave_weight=0.1):
    if force:
        return False
    chain = VARIANTS[variant]["chain"]
    if stage == "pretrain":
        return (pretrain_dir(dataset, VARIANTS[variant]["tag"]) / "G_best.pth").exists()
    use_wave = (VARIANTS[variant]["env"].get("PWGAIN_JOINT_WAVE", str(wave_weight)) != "0"
                and float(wave_weight) > 0)
    if stage == "joint":
        out = joint_dir(dataset, VARIANTS[variant]["tag"], chain, use_wave,
                        lambda_pred=lambda_pred, recon_weight=recon_weight, wave_weight=wave_weight)
        return (out / "joint_best.pth").exists() or (out / "joint_last.pth").exists()
    if stage == "eval":
        out = joint_dir(dataset, VARIANTS[variant]["tag"], chain, use_wave,
                        lambda_pred=lambda_pred, recon_weight=recon_weight, wave_weight=wave_weight)
        return (out / f"test_{chain}.npy").exists()
    return False


def run_stage(stage, variant, dataset, oracle=False, force=False,
              dry_run=False, reuse_ckpt=None,
              lambda_pred=0.1, recon_weight=10.0, wave_weight=0.1):
    spec = VARIANTS[variant]
    chain = spec["chain"]

    if reuse_ckpt and stage in ("pretrain", "joint"):
        print(f"[reuse] {variant} 跳过 {stage}，直接使用已训练权重：{reuse_ckpt}")
        return

    gain = None
    if stage == "joint" and not spec["pretrain"]:
        gain = full_checkpoint(dataset)
        if not gain.exists() and not dry_run:
            raise FileNotFoundError(
                f"w/o Joint 需要 Full 的预训练补全权重，但未找到：{gain}\n"
                "请先运行 --stages pretrain --variants full"
            )

    if skipped_if_exists(stage, dataset, variant, force,
                         lambda_pred=lambda_pred, recon_weight=recon_weight, wave_weight=wave_weight):
        print(f"[skip] {variant} {stage} 结果已存在（--force 可重跑）")
        return

    cmd = [sys.executable, str(entry_script(dataset))]
    if stage == "pretrain":
        cmd.append("train")
    elif stage == "joint":
        cmd += ["joint", chain]
    elif stage == "eval":
        cmd += ["joint_test", chain]
        if chain == "D" and not oracle:
            cmd.append("--no-oracle")
    else:
        raise ValueError(f"未知 stage: {stage}")

    log_dir = ROOT / "ablation_experiment" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{dataset}_{spec['tag']}_{stage}.log"
    env = build_env(variant, dataset, gain_pretrain=gain,
                    lambda_pred=lambda_pred, recon_weight=recon_weight, wave_weight=wave_weight)
    if reuse_ckpt and stage == "eval":
        if not Path(reuse_ckpt).exists() and not dry_run:
            raise FileNotFoundError(f"指定的已训练权重不存在：{reuse_ckpt}")
        env["PWGAIN_JOINT_CKPT"] = str(reuse_ckpt)

    print("\n" + "=" * 78)
    print(f"[ablation] {spec['label']} | stage={stage} | dataset={dataset} | chain={chain}")
    print("$ " + " ".join(cmd))
    for key in ("PWGAIN_EXP_TAG", "PWGAIN_INPUT_STEPS", "PWGAIN_BATCH_SIZE",
                "PWGAIN_LAMBDA_PRED", "PWGAIN_JOINT_RECON_WEIGHT",
                "PWGAIN_CUE", "PWGAIN_WAVELET", "PWGAIN_KGPM",
                "PWGAIN_JOINT_WAVE", "PWGAIN_GAIN_PRETRAIN", "PWGAIN_JOINT_CKPT"):
        val = env.get(key)
        if val and val != "1":
            print(f"  {key}={val}")
    print(f"  log={log_path}")
    print("=" * 78)
    if dry_run:
        return

    with open(log_path, "w", encoding="utf-8", newline="") as log:
        proc = subprocess.Popen(
            cmd, cwd=str(ROOT), env=env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, encoding="utf-8",
            errors="replace", bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="")
            log.write(line)
            log.flush()
        code = proc.wait()
    if code != 0:
        raise subprocess.CalledProcessError(code, cmd)


def resolve_checkpoint(path):
    """接受 checkpoint 文件或联合训练输出目录，返回实际权重路径。"""
    p = Path(path).expanduser()
    if not p.is_absolute():
        p = ROOT / p
    if p.is_file():
        return p.resolve()
    best = p / "joint_best.pth"
    last = p / "joint_last.pth"
    if best.exists():
        return best.resolve()
    if last.exists():
        return last.resolve()
    return best.resolve()


def main():
    parser = argparse.ArgumentParser(description="PWGAIN 四项消融实验")
    parser.add_argument("--dataset", choices=["25d", "era5"], default="25d")
    parser.add_argument("--variants", default="full,baseline,woCue,woWavelet,woKGPM,woJoint",
                        help="逗号分隔；顺序会强制 Full 在最前（供 woJoint 复用预训练权重）")
    parser.add_argument("--stages", default="pretrain,joint,eval",
                        help="pretrain,joint,eval；可单独执行")
    parser.add_argument("--oracle", action="store_true", help="D 链路额外计算 oracle 上界")
    parser.add_argument("--force", action="store_true", help="忽略已有结果并重跑")
    parser.add_argument("--dry-run", action="store_true", help="只打印命令和环境，不执行")
    parser.add_argument("--reuse-full", default="",
                        help="复用已训练的 Full 结果目录或 joint_best.pth，不重训")
    parser.add_argument("--reuse-wo-joint", default="",
                        help="复用已训练的 C 链路结果目录或 joint_best.pth，不重训")
    parser.add_argument("--lambda-pred", type=float, default=0.1,
                        help="联合训练预测损失权重（默认 0.1，可传 BO 最优值）")
    parser.add_argument("--recon-weight", type=float, default=10.0,
                        help="联合训练重建损失权重（默认 10.0，可传 BO 最优值）")
    parser.add_argument("--wave-weight", type=float, default=0.1,
                        help="联合训练高频小波损失权重（默认 0.1，可传 BO 最优值）")
    args = parser.parse_args()

    requested = [v.strip() for v in args.variants.split(",") if v.strip()]
    unknown = [v for v in requested if v not in VARIANTS]
    if unknown:
        parser.error(f"未知变体: {unknown}；可选 {list(VARIANTS)}")
    # 保证 full 永远排在最前（woJoint 依赖 full 的预训练权重）
    order = (["full"] if "full" in requested else []) + [v for v in VARIANTS if v in requested and v != "full"]
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    unknown_stages = [s for s in stages if s not in ("pretrain", "joint", "eval")]
    if unknown_stages:
        parser.error(f"未知 stage: {unknown_stages}")

    reuse = {}
    if args.reuse_full:
        reuse["full"] = resolve_checkpoint(args.reuse_full)
    if args.reuse_wo_joint:
        reuse["woJoint"] = resolve_checkpoint(args.reuse_wo_joint)

    for variant in order:
        ckpt = reuse.get(variant)
        for stage in stages:
            if stage == "pretrain" and not VARIANTS[variant]["pretrain"]:
                print(f"[skip] {variant} 不单独预训练，复用 Full 的补全权重")
                continue
            run_stage(stage, variant, args.dataset, oracle=args.oracle,
                      force=args.force, dry_run=args.dry_run, reuse_ckpt=ckpt,
                      lambda_pred=args.lambda_pred, recon_weight=args.recon_weight,
                      wave_weight=args.wave_weight)

    print("\n全部指定消融阶段结束。生成汇总表：")
    print(f"  python ablation_experiment/summarize_ablation.py --dataset {args.dataset}")


if __name__ == "__main__":
    main()
