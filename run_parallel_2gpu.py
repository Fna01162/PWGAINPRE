# -*- coding: utf-8 -*-
"""PWGAINPRE 双显卡无冲突并行实验总控脚本（支持自动波次调度 + 双终端手动分跑）。

设计原则（严格隔离、零文件竞争、双卡负载均衡）：
  - 通过 CUDA_VISIBLE_DEVICES 为每条流水线绑定独立显卡，并限制每卡 OMP/MKL 线程与
    DataLoader worker 数，避免双进程互相抢占 CPU 与内存。
  - 所有并行任务写入的目录、模型权重、CSV 表与日志文件路径完全不相交：

  ┌─────────────────────────────────────────────────────────────────────────┐
  │ Phase 0 [单卡独占 GPU 0，~1-2 min]                                       │
  │   verify（补丁回归自检） -> complexity（表 5 延迟/显存，独占测防干扰）      │
  ├─────────────────────────────────────────────────────────────────────────┤
  │ Wave 1 [双卡并发，零目录交集]                                             │
  │   GPU 0: ncrw_ours (pretrain+D+C) -> ncrw_abl_part1 (baseline, woCue)   │
  │   GPU 1: ncrw_baselines (30/10/50%) -> era5_ours -> era5_baselines      │
  ├─────────────────────────────────────────────────────────────────────────┤
  │ Wave 2 [等待 Wave 1 汇合后双卡并发，零目录交集]                            │
  │   GPU 0: ncrw_ours_eval + summarize_rates -> sensitivity (+ 可选 BO)    │
  │   GPU 1: ncrw_abl_part2 (woWavelet, woKGPM, full, woJoint + summarize)  │
  │          -> era5_ours_eval + summarize -> era5_ablation (全6变体+汇总)   │
  ├─────────────────────────────────────────────────────────────────────────┤
  │ Phase 3 [收尾汇总，无需 GPU，~5s]                                         │
  │   collect -> 自动回填 PWGAINPRE_All_Figures_Data_FILLED.xlsx            │
  └─────────────────────────────────────────────────────────────────────────┘

常用启动方式（项目根目录，已激活 PyTorch 环境）：
  # 方式 A（推荐）：一条命令自动调度双卡全跑（支持中断后直接重跑，自动跳过已完成项）
  python run_parallel_2gpu.py --gpus 0,1 --clean-stale

  # 预览全部双卡波次与命令（不执行训练）
  python run_parallel_2gpu.py --gpus 0,1 --dry-run

  # 若 ERA5 仅跑 30% 主实验、并附带贝叶斯优化：
  python run_parallel_2gpu.py --gpus 0,1 --era5-rates 30 --with-bo

  # 方式 B：手动开两个终端各盯一张卡（tqdm 单行刷新不刷屏）
  #   先在终端 1 跑前置检查：
  python run_parallel_2gpu.py --gpu 0 --worker phase0 --clean-stale
  #   Wave 1（同时在两个终端跑）：
  python run_parallel_2gpu.py --gpu 0 --worker wave1_gpu0
  python run_parallel_2gpu.py --gpu 1 --worker wave1_gpu1
  #   Wave 2（等 Wave 1 两个终端都结束后，再同时跑）：
  python run_parallel_2gpu.py --gpu 0 --worker wave2_gpu0
  python run_parallel_2gpu.py --gpu 1 --worker wave2_gpu1
  # 方式 D（推荐先 BO 寻优）：终端 1 跑预训练+BO，终端 2 同步跑基线+ERA5：
  python run_parallel_2gpu.py --gpu 0 --worker bo_only --bo-trials 15
  python run_parallel_2gpu.py --gpu 1 --worker wave1_gpu1
  #   拿到 BO 最优三参后，直接传入 --lambda-pred / --recon-weight / --wave-weight 跑主实验与消融。
  #   最后汇总回填 Excel：
  python run_parallel_2gpu.py --worker collect

  # 方式 C：按数据集粗粒度双卡分跑（终端 1 全跑 NCRW，终端 2 全跑 ERA5）
  python run_parallel_2gpu.py --gpu 0 --worker all_ncrw
  python run_parallel_2gpu.py --gpu 1 --worker all_era5
"""

import argparse
import csv
import glob
import os
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOG_ROOT = ROOT / "experiment_logs"

CLEAN_ENV_KEYS = (
    "PWGAIN_DATASET", "PWGAIN_EXP_TAG", "PWGAIN_GAIN_PRETRAIN", "PWGAIN_JOINT_CKPT",
    "PWGAIN_PRED_INPUT", "PWGAIN_JOINT_WAVE", "PWGAIN_JOINT_WAVE_HF",
    "PWGAIN_CUE", "PWGAIN_REFINER", "PWGAIN_WAVELET", "PWGAIN_KGPM", "PWGAIN_PHYSICS",
    "PWGAIN_JOINT_DETACH", "PWGAIN_CIRCULAR", "PWGAIN_TOPO", "PWGAIN_NAFBLOCK",
    "PWGAIN_AXIAL", "PWGAIN_SIMPLEGATE", "PWGAIN_LAMBDA_PRED",
    "PWGAIN_JOINT_RECON_WEIGHT", "PWGAIN_INPUT_STEPS", "PWGAIN_MULTI_STEP",
    "PWGAIN_BATCH_SIZE", "PWGAIN_BASELINE_CUE", "ERA5_SMOKE",
)

BASE_ENV = {
    "PYTHONUTF8": "1",
    "PYTHONIOENCODING": "utf-8",
    "KMP_DUPLICATE_LIB_OK": "TRUE",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "PWGAIN_PRED_INPUT": "fill",
    "PWGAIN_JOINT_WAVE": "0.1",
    "PWGAIN_JOINT_WAVE_HF": "1",
    "PWGAIN_CUE": "1",
    "PWGAIN_REFINER": "1",
    "PWGAIN_WAVELET": "1",
    "PWGAIN_KGPM": "1",
    "PWGAIN_PHYSICS": "1",
    "PWGAIN_CIRCULAR": "1",
    "PWGAIN_TOPO": "1",
    "PWGAIN_NAFBLOCK": "1",
    "PWGAIN_AXIAL": "1",
    "PWGAIN_SIMPLEGATE": "1",
    "PWGAIN_BASELINE_CUE": "0",
}


# =============================================================================
# 路径与环境构造
# =============================================================================
def _joint_dir_name(tin, tout, chain, ds_tag, lp=0.1, rw=10.0, wv=0.1):
    name = f"joint_pred_Tin{tin}_Tout{tout}_lp{float(lp)}_{chain}_{ds_tag}"
    if float(rw) != 10.0:
        name += f"_rw{float(rw):g}"
    name += "_vfill"
    if float(wv) > 0:
        name += f"_wv{float(wv):g}_hf"
    return name


def ncrw_paths(args=None):
    lp = args.lambda_pred if args is not None else 0.1
    rw = args.recon_weight if args is not None else 10.0
    wv = args.wave_weight if args is not None else 0.1
    pre = ROOT / "outputs_single_v" / (
        "outputs_PPNAF_AZI_34km_CIR_aztv0.02_h0.3_bot_wavelet_phy_0.1_retrain30_25d"
    )
    # [UNIFY Tin=12] 全项目 NCRW 统一固定 Tin=12, Tout=36，并支持直接传入 BO 最优权重
    joint_d = ROOT / "outputs_single_v" / _joint_dir_name(12, 36, "D", "25d", lp, rw, wv)
    joint_c = ROOT / "outputs_single_v" / _joint_dir_name(12, 36, "C", "25d", lp, rw, wv)
    return pre, joint_d, joint_c


def era5_paths():
    base = ROOT / "ERA5_grid_experiment" / "outputs_single_v"
    pre = base / "outputs_ERA5_grid_blocks"
    joint_d = base / "joint_pred_Tin6_Tout6_lp0.1_D_ERA5_vfill_wv0.1_hf"
    joint_c = base / "joint_pred_Tin6_Tout6_lp0.1_C_ERA5_vfill_wv0.1_hf"
    return pre, joint_d, joint_c


def has_ckpt(directory, names=("joint_best.pth", "joint_last.pth")):
    return any((Path(directory) / n).exists() for n in names)


def make_env(gpu_id=None, extra=None, threads=4, num_workers=None,
             seed=42, resume=False, deterministic=False, prefetch=True):
    env = os.environ.copy()
    for k in CLEAN_ENV_KEYS:
        env.pop(k, None)
    env.update(BASE_ENV)
    # 统一注入随机种子、续训、提速与线程隔离参数（无需在 PowerShell 手动设 $env:）
    env["PWGAIN_SEED"] = str(seed)
    env["PWGAIN_RESUME"] = "1" if resume else "0"
    env["PWGAIN_PREFETCH"] = "1" if prefetch else "0"
    env["PWGAIN_CUDNN_BENCHMARK"] = "0" if deterministic else "1"
    env["PWGAIN_CUDNN_DETERMINISTIC"] = "1" if deterministic else "0"
    env["OMP_NUM_THREADS"] = str(threads)
    env["MKL_NUM_THREADS"] = str(threads)
    if num_workers is not None:
        env["PWGAIN_NUM_WORKERS"] = str(num_workers)
    if gpu_id is not None and str(gpu_id).strip() != "":
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id).strip()
    if extra:
        for k, v in extra.items():
            if v is None:
                env.pop(k, None)
            else:
                env[k] = str(v)
    return env


def run_cmd(tag, cmd, gpu_id=None, cwd=None, env_extra=None,
            dry_run=False, skip_if=None, force=False,
            quiet_child=False, threads=4, num_workers=None,
            seed=42, resume=False, deterministic=False, prefetch=True):
    """执行单个子命令，带 GPU 隔离、跳过检查与独立日志落盘。"""
    cwd = Path(cwd) if cwd else ROOT
    gpu_tag = f"gpu{gpu_id}" if gpu_id is not None else "cpu"

    if skip_if is not None and not force:
        targets = skip_if if isinstance(skip_if, (list, tuple)) else [skip_if]
        if all(Path(t).exists() for t in targets):
            rel = ", ".join(
                str(Path(t).relative_to(ROOT)) if Path(t).is_relative_to(ROOT) else str(t)
                for t in targets
            )
            print(f"  [{gpu_tag.upper()}][SKIP] {tag} — 已存在: {rel}", flush=True)
            return

    env = make_env(gpu_id=gpu_id, extra=env_extra, threads=threads, num_workers=num_workers, seed=seed, resume=resume, deterministic=deterministic, prefetch=prefetch)
    shown_env = []
    if gpu_id is not None:
        shown_env.append(f"CUDA_VISIBLE_DEVICES={gpu_id}")
    if env_extra:
        shown_env.extend(f"{k}={v}" for k, v in env_extra.items() if v is not None)

    print(f"\n[{gpu_tag.upper()}][RUN] {tag}", flush=True)
    print(f"  cwd : {cwd}", flush=True)
    print(f"  cmd : {' '.join(str(c) for c in cmd)}", flush=True)
    if shown_env:
        print(f"  env : {', '.join(shown_env)}", flush=True)

    if dry_run:
        return

    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_tag = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in tag)
    log_path = LOG_ROOT / f"{ts}_{gpu_tag}_{safe_tag}.log"

    t0 = time.perf_counter()
    with open(log_path, "w", encoding="utf-8", newline="") as lf:
        lf.write(f"# TAG: {tag}\n# GPU: {gpu_tag}\n# CWD: {cwd}\n# CMD: {' '.join(map(str, cmd))}\n\n")
        if quiet_child:
            # 双卡自动并发模式：stdout/stderr 全部进该卡独立日志，主控制台只输出简洁状态行
            proc = subprocess.Popen(
                [str(c) for c in cmd],
                cwd=str(cwd),
                env=env,
                stdout=lf,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            rc = proc.wait()
        else:
            # 单终端模式：stdout 实时打印并写日志，stderr 直通终端让 tqdm 单行刷新不刷屏
            proc = subprocess.Popen(
                [str(c) for c in cmd],
                cwd=str(cwd),
                env=env,
                stdout=subprocess.PIPE,
                stderr=None,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                print(line, end="")
                lf.write(line)
                lf.flush()
            rc = proc.wait()

    dt = time.perf_counter() - t0
    if rc != 0:
        raise RuntimeError(f"[{gpu_tag.upper()}] 阶段 [{tag}] 失败 (exit={rc})，日志：{log_path}")
    print(f"  [{gpu_tag.upper()}][DONE] {tag} ({dt:.1f}s) | log: {log_path.name}", flush=True)


# =============================================================================
# 清理受旧 bug 污染的缓存
# =============================================================================
def clean_stale_caches(dry_run=False):
    print("\n" + "=" * 78)
    print("🧹 清理旧 bug 污染缓存（旧版验证集 test_*.npy、恒定28%掩码与 USE_CUE=True 基线缓存）")
    print("=" * 78)
    patterns = [
        str(ROOT / "outputs_single_v" / "*" / "test_C.npy"),
        str(ROOT / "outputs_single_v" / "*" / "test_D.npy"),
        str(ROOT / "outputs_single_v" / "*" / "test_D_oracle.npy"),
        str(ROOT / "ERA5_grid_experiment" / "outputs_single_v" / "*" / "test_C.npy"),
        str(ROOT / "ERA5_grid_experiment" / "outputs_single_v" / "*" / "test_D.npy"),
        str(ROOT / "compare" / "outputs" / "25d" / "ckpt_*.pth"),
        str(ROOT / "compare" / "outputs" / "25d" / "completed_*.npy"),
        str(ROOT / "compare" / "outputs" / "25d" / "table4*.csv"),
        str(ROOT / "compare" / "outputs" / "25d" / "ours_real_*.csv"),
        str(ROOT / "ERA5_grid_experiment" / "compare_outputs" / "ckpt_*.pth"),
        str(ROOT / "ERA5_grid_experiment" / "compare_outputs" / "completed_*.npy"),
        str(ROOT / "ERA5_grid_experiment" / "compare_outputs" / "table4*.csv"),
        str(ROOT / "ERA5_grid_experiment" / "compare_outputs" / "ours_real_*.csv"),
    ]
    matched = sorted(set(p for pat in patterns for p in glob.glob(pat)))
    if not matched:
        print("  未发现需清理的旧缓存文件。")
        return
    for p in matched:
        rel = os.path.relpath(p, ROOT)
        if dry_run:
            print(f"  [DRY-RUN RM] {rel}")
        else:
            os.remove(p)
            print(f"  [REMOVED] {rel}")
    print(f"  共处理 {len(matched)} 个旧缓存文件。")


# =============================================================================
# 原子任务块（每个块写入路径清晰独立）
# =============================================================================
def _rt_kw(args):
    return dict(
        threads=args.threads,
        num_workers=args.num_workers,
        seed=args.seed,
        resume=args.resume,
        deterministic=args.deterministic,
        prefetch=not args.no_prefetch,
    )


def _ncrw_env(args):
    return {
        "PWGAIN_DATASET": "25d",
        "PWGAIN_INPUT_STEPS": "12",
        "PWGAIN_MULTI_STEP": "1,4,7,14,21,36",
        "PWGAIN_BATCH_SIZE": "2",
        "PWGAIN_LAMBDA_PRED": f"{float(args.lambda_pred):g}",
        "PWGAIN_JOINT_RECON_WEIGHT": f"{float(args.recon_weight):g}",
        "PWGAIN_JOINT_WAVE": f"{float(args.wave_weight):g}",
    }


def task_verify(args, gpu_id, quiet=False):
    data_files = [
        ROOT / "dataset" / "split_32_25d_byday" / "train.npy",
        ROOT / "dataset" / "split_32_25d_byday" / "val.npy",
        ROOT / "dataset" / "split_32_25d_byday" / "test.npy",
        ROOT / "dataset" / "era5_split" / "train.npy",
        ROOT / "dataset" / "era5_split" / "val.npy",
        ROOT / "dataset" / "era5_split" / "test.npy",
    ]
    for df in data_files:
        st = f"OK ({df.stat().st_size / 1e6:.1f} MB)" if df.exists() else "MISSING!"
        print(f"  [DATA] {df.relative_to(ROOT)} -> {st}", flush=True)

    verify_py = r"""
import sys, os, torch, numpy as np
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "compare"))
from config import Config
from untils.data import generate_v2d_structural_missing_mask
from untils.refiner import ResidualRefiner, apply_refiner, build_refiner_input
from untils.wavelet import haar_dwt2_multi
from predictor import WindFieldPredictor
from common import cfg as ccfg
from baselines.nn_models import MaskAwareConv2d, BRITS

print("  PyTorch:", torch.__version__, "| Visible CUDA count:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(f"    cuda:{i} -> {torch.cuda.get_device_name(i)}")

v = torch.ones(1, 1, 85, 125); v[:, :, :, [73, 74, 75]] = 0.0
rates_got = {}
for r in (0.10, 0.30, 0.50):
    vals = [float((generate_v2d_structural_missing_mask(1, 85, 125, "cpu", r, seed=100+i, valid_mask=v)[0] * v).sum() / v.sum()) for i in range(15)]
    m = float(np.mean(vals)); rates_got[r] = round(m, 4)
    assert abs(m - r) < 0.02, f"V2d rate {r} failed: {m}"
print("  [PASS] 1. V2d rates:", rates_got)

cfg = Config(); cfg.target_idx = 9
R = ResidualRefiner(in_channels=13, base_filter=8)
with torch.no_grad():
    R.dec[-1].conv.weight.fill_(0.005); R.dec[-1].conv.bias.fill_(0.02)
vg = torch.zeros(1, 1, 91, 128, requires_grad=True)
xin = torch.zeros(1, 4, 10, 91, 128); hm = torch.ones(1, 4, 10, 91, 128)
art = torch.zeros(1, 4, 10, 91, 128); art[:, :, :, 20:40, 30:50] = 1.0
given = hm * (1.0 - art)
assert build_refiner_input(vg, xin, given, hm, cfg, torch.device("cpu"), use_wavelet=True).shape == (1, 13, 1, 91, 128)
vref = apply_refiner(R, vg, xin[:, :, 9:10], given[:, :, 9], hm[:, :, 9], hm[:, :, 9], cfg, torch.device("cpu"))
((vref[:, :, 20:40, 30:50] ** 2).mean()).backward()
rgrad = sum(p.grad.abs().sum().item() for p in R.parameters() if p.grad is not None)
assert rgrad > 1e-4
print(f"  [PASS] 2. Refiner 5D mask & hole grad={rgrad:.4f}")

dwt = haar_dwt2_multi(torch.randn(1, 1, 61, 61), levels=2)
assert dwt[0][0].shape == (1, 1, 31, 31) and dwt[1][0].shape == (1, 1, 16, 16)
assert ccfg.USE_CUE is False
pc = MaskAwareConv2d(4, 8, partial=True); pc.bias.data.fill_(5.0)
assert pc(torch.randn(1, 4, 16, 16), torch.zeros(1, 1, 16, 16))[0].abs().max().item() == 0.0
b = BRITS(16, 64, 16); mb = (torch.rand(2, 6, 64) > 0.3).float()
assert b(torch.randn(2, 6, 64), mb, b._make_delta(mb)).shape == (2, 6, 16)
assert WindFieldPredictor(1, 8, 1, 3, 4)(torch.randn(1, 6, 1, 91, 128)).shape == (1, 4, 1, 91, 128)
print("  [PASS] 3-5. Haar 61x61 / HESS / BRITS / Predictor / USE_CUE=False OK")
"""
    run_cmd("verify_regression", [sys.executable, "-c", verify_py],
            gpu_id=gpu_id, dry_run=args.dry_run, quiet_child=quiet,
            **_rt_kw(args))


def task_complexity(args, gpu_id, quiet=False):
    out_csv = ROOT / "complexity_table5.csv"
    cmd = [
        sys.executable, str(ROOT / "measure_complexity.py"),
        "--warmup", "2" if args.smoke else "10",
        "--iters", "5" if args.smoke else "50",
        "--out", str(out_csv),
    ]
    run_cmd("table5_complexity", cmd, gpu_id=gpu_id,
            env_extra=_ncrw_env(args), dry_run=args.dry_run,
            skip_if=out_csv, force=args.force, quiet_child=quiet,
            **_rt_kw(args))


def task_ncrw_ours(args, gpu_id, quiet=False):
    pre_dir, d_dir, c_dir = ncrw_paths(args)
    env_25d = _ncrw_env(args)
    kw = dict(gpu_id=gpu_id, env_extra=env_25d, dry_run=args.dry_run,
              force=args.force, quiet_child=quiet, **_rt_kw(args))

    run_cmd("ncrw_pretrain", [sys.executable, "main.py", "train"],
            skip_if=pre_dir / "G_best.pth", **kw)
    run_cmd("ncrw_joint_D", [sys.executable, "main.py", "joint", "D"],
            skip_if=(d_dir / "joint_best.pth" if not has_ckpt(d_dir) else d_dir), **kw)
    run_cmd("ncrw_test_D", [sys.executable, "main.py", "joint_test", "D", "--no-oracle"],
            skip_if=d_dir / "test_D.npy", **kw)
    run_cmd("ncrw_joint_C", [sys.executable, "main.py", "joint", "C"],
            skip_if=(c_dir / "joint_best.pth" if not has_ckpt(c_dir) else c_dir), **kw)
    run_cmd("ncrw_test_C", [sys.executable, "main.py", "joint_test", "C"],
            skip_if=c_dir / "test_C.npy", **kw)


def task_ncrw_baselines(args, gpu_id, quiet=False):
    comp_dir = ROOT / "compare"
    out_dir = comp_dir / "outputs" / "25d"
    env_25d = _ncrw_env(args)
    rates = [0.3] if args.ncrw_rates == "30" else [0.3, 0.1, 0.5]
    smoke_comp = ["--limit", "10", "--train-limit", "20", "--epochs", "2"] if args.smoke else []
    kw = dict(gpu_id=gpu_id, cwd=comp_dir, env_extra=env_25d, dry_run=args.dry_run,
              force=args.force, quiet_child=quiet, **_rt_kw(args))

    for r in rates:
        r_pct = int(round(r * 100))
        ck = [] if (args.retrain_each_rate or abs(r - 0.3) < 1e-6) else ["--ckpt-rate", "0.3"]
        run_cmd(f"ncrw_comp_r{r_pct}",
                [sys.executable, "run_completion.py", "--rate", str(r), *ck, *smoke_comp],
                skip_if=out_dir / f"table4X_completion_test_{r_pct}.csv", **kw)
        run_cmd(f"ncrw_down_r{r_pct}",
                [sys.executable, "run_downstream.py", "--rate", str(r), *ck, *smoke_comp],
                skip_if=out_dir / f"table4Y_downstream_test_{r_pct}.csv", **kw)


def task_ncrw_ours_eval(args, gpu_id, quiet=False):
    comp_dir = ROOT / "compare"
    out_dir = comp_dir / "outputs" / "25d"
    env_25d = _ncrw_env(args)
    rates = [0.3] if args.ncrw_rates == "30" else [0.3, 0.1, 0.5]
    smoke_ours = ["--limit", "10"] if args.smoke else []
    kw = dict(gpu_id=gpu_id, cwd=comp_dir, env_extra=env_25d, dry_run=args.dry_run,
              force=args.force, quiet_child=quiet, **_rt_kw(args))

    for r in rates:
        r_pct = int(round(r * 100))
        for ch in ("D", "C"):
            run_cmd(f"ncrw_ours_{ch}_r{r_pct}",
                    [sys.executable, "run_ours_eval.py", "--chain", ch, "--rate", str(r),
                     "--mask", "mixed", *smoke_ours],
                    skip_if=out_dir / f"ours_real_{ch}_test_{r_pct}.csv", **kw)
    run_cmd("ncrw_summarize_rates", [sys.executable, "summarize_rates.py"], **kw)


def task_ncrw_ablation_part(args, gpu_id, variants_str, reuse_main=False, run_summary=False, quiet=False):
    _, d_dir, c_dir = ncrw_paths(args)
    w_flags = [
        "--lambda-pred", f"{float(args.lambda_pred):g}",
        "--recon-weight", f"{float(args.recon_weight):g}",
        "--wave-weight", f"{float(args.wave_weight):g}",
    ]
    cmd = [
        sys.executable, str(ROOT / "ablation_experiment" / "run_ablation.py"),
        "--dataset", "25d",
        "--variants", variants_str,
        *w_flags,
    ]
    if reuse_main:
        if has_ckpt(d_dir) or args.dry_run:
            cmd += ["--reuse-full", str(d_dir)]
        if has_ckpt(c_dir) or args.dry_run:
            cmd += ["--reuse-wo-joint", str(c_dir)]
    if args.force:
        cmd.append("--force")

    tag = "ncrw_abl_" + variants_str.replace(",", "_")
    run_cmd(tag, cmd, gpu_id=gpu_id, dry_run=args.dry_run, quiet_child=quiet,
            **_rt_kw(args))
    if run_summary:
        run_cmd("ncrw_ablation_sum",
                [sys.executable, str(ROOT / "ablation_experiment" / "summarize_ablation.py"),
                 "--dataset", "25d", *w_flags],
                gpu_id=gpu_id, dry_run=args.dry_run, quiet_child=quiet,
                **_rt_kw(args))


def task_era5_ours(args, gpu_id, quiet=False):
    pre_dir, d_dir, c_dir = era5_paths()
    e_main = ROOT / "ERA5_grid_experiment" / "main.py"
    env_e = {"PWGAIN_CIRCULAR": "0", "PWGAIN_TOPO": "0"}
    if args.smoke:
        env_e["ERA5_SMOKE"] = "1"
    kw = dict(gpu_id=gpu_id, env_extra=env_e, dry_run=args.dry_run,
              force=args.force, quiet_child=quiet, **_rt_kw(args))

    run_cmd("era5_pretrain", [sys.executable, str(e_main), "train"],
            skip_if=pre_dir / "G_best.pth", **kw)
    run_cmd("era5_joint_D", [sys.executable, str(e_main), "joint", "D"],
            skip_if=(d_dir / "joint_best.pth" if not has_ckpt(d_dir) else d_dir), **kw)
    run_cmd("era5_test_D", [sys.executable, str(e_main), "joint_test", "D", "--no-oracle"],
            skip_if=d_dir / "test_D.npy", **kw)
    run_cmd("era5_joint_C", [sys.executable, str(e_main), "joint", "C"],
            skip_if=(c_dir / "joint_best.pth" if not has_ckpt(c_dir) else c_dir), **kw)
    run_cmd("era5_test_C", [sys.executable, str(e_main), "joint_test", "C"],
            skip_if=c_dir / "test_C.npy", **kw)


def task_era5_baselines(args, gpu_id, quiet=False):
    e_dir = ROOT / "ERA5_grid_experiment"
    out_dir = e_dir / "compare_outputs"
    env_e = {"PWGAIN_CIRCULAR": "0", "PWGAIN_TOPO": "0"}
    if args.smoke:
        env_e["ERA5_SMOKE"] = "1"
    rates = [0.3] if args.era5_rates == "30" else [0.3, 0.1, 0.5]
    smoke_comp = ["--limit", "10", "--train-limit", "20", "--epochs", "2"] if args.smoke else []
    kw = dict(gpu_id=gpu_id, env_extra=env_e, dry_run=args.dry_run,
              force=args.force, quiet_child=quiet, **_rt_kw(args))

    for r in rates:
        r_pct = int(round(r * 100))
        ck = [] if (args.retrain_each_rate or abs(r - 0.3) < 1e-6) else ["--ckpt-rate", "0.3"]
        run_cmd(f"era5_comp_r{r_pct}",
                [sys.executable, str(e_dir / "compare_completion.py"), "--rate", str(r), *ck, *smoke_comp],
                skip_if=out_dir / f"table4X_completion_test_{r_pct}.csv", **kw)
        run_cmd(f"era5_down_r{r_pct}",
                [sys.executable, str(e_dir / "compare_downstream.py"), "--rate", str(r), *ck, *smoke_comp],
                skip_if=out_dir / f"table4Y_downstream_test_{r_pct}.csv", **kw)


def task_era5_ours_eval(args, gpu_id, quiet=False):
    e_dir = ROOT / "ERA5_grid_experiment"
    out_dir = e_dir / "compare_outputs"
    env_e = {"PWGAIN_CIRCULAR": "0", "PWGAIN_TOPO": "0"}
    if args.smoke:
        env_e["ERA5_SMOKE"] = "1"
    rates = [0.3] if args.era5_rates == "30" else [0.3, 0.1, 0.5]
    smoke_ours = ["--limit", "10"] if args.smoke else []
    kw = dict(gpu_id=gpu_id, env_extra=env_e, dry_run=args.dry_run,
              force=args.force, quiet_child=quiet, **_rt_kw(args))

    for r in rates:
        r_pct = int(round(r * 100))
        for ch in ("D", "C"):
            run_cmd(f"era5_ours_{ch}_r{r_pct}",
                    [sys.executable, str(e_dir / "compare_ours_eval.py"), "--chain", ch,
                     "--rate", str(r), "--mask", "mixed", *smoke_ours],
                    skip_if=out_dir / f"ours_real_{ch}_test_{r_pct}.csv", **kw)
    run_cmd("era5_summarize_rates",
            [sys.executable, "-c",
             "import sys; sys.path.insert(0, 'ERA5_grid_experiment'); "
             "from era5_adapter import run_compare; run_compare('summarize_rates')"],
            **kw)


def task_era5_ablation(args, gpu_id, quiet=False):
    _, d_dir, c_dir = era5_paths()
    cmd = [
        sys.executable, str(ROOT / "ablation_experiment" / "run_ablation.py"),
        "--dataset", "era5",
        "--variants", "full,baseline,woCue,woWavelet,woKGPM,woJoint",
    ]
    if has_ckpt(d_dir) or args.dry_run:
        cmd += ["--reuse-full", str(d_dir)]
    if has_ckpt(c_dir) or args.dry_run:
        cmd += ["--reuse-wo-joint", str(c_dir)]
    if args.force:
        cmd.append("--force")

    run_cmd("era5_ablation_run", cmd, gpu_id=gpu_id, dry_run=args.dry_run,
            quiet_child=quiet, **_rt_kw(args))
    run_cmd("era5_ablation_sum",
            [sys.executable, str(ROOT / "ablation_experiment" / "summarize_ablation.py"), "--dataset", "era5"],
            gpu_id=gpu_id, dry_run=args.dry_run, quiet_child=quiet,
            **_rt_kw(args))


def task_bo_only(args, gpu_id, quiet=False):
    """先训 25d 预训练 G_best.pth，然后直接跑 Optuna 贝叶斯优化寻优（适合 GPU 0 先寻优、GPU 1 并发跑基线）。"""
    pre_dir, _, _ = ncrw_paths(args)
    run_cmd("ncrw_pretrain", [sys.executable, "main.py", "train"],
            gpu_id=gpu_id, env_extra=_ncrw_env(args), dry_run=args.dry_run,
            skip_if=pre_dir / "G_best.pth", force=args.force,
            quiet_child=quiet, **_rt_kw(args))
    cmd_bo = [
        sys.executable, str(ROOT / "sensitivity_experiment" / "run_sensitivity.py"),
        "--dataset", "25d", "--mode", "bo",
        "--n-trials", str(args.bo_trials),
        "--gain-pretrain", str(pre_dir / "G_best.pth"),
    ]
    run_cmd("sensitivity_bo", cmd_bo, gpu_id=gpu_id, dry_run=args.dry_run,
            quiet_child=quiet, **_rt_kw(args))


def task_sensitivity(args, gpu_id, quiet=False):
    pre_dir, _, _ = ncrw_paths(args)
    sens_py = ROOT / "sensitivity_experiment" / "run_sensitivity.py"
    sum_py = ROOT / "sensitivity_experiment" / "summarize_sensitivity.py"

    cmd_single = [
        sys.executable, str(sens_py), "--dataset", "25d", "--mode", "single",
        "--gain-pretrain", str(pre_dir / "G_best.pth"),
    ]
    if args.force:
        cmd_single.append("--force")
    run_cmd("sensitivity_single", cmd_single, gpu_id=gpu_id, dry_run=args.dry_run,
            quiet_child=quiet, **_rt_kw(args))
    run_cmd("sensitivity_single_sum",
            [sys.executable, str(sum_py), "--dataset", "25d", "--mode", "single"],
            gpu_id=gpu_id, dry_run=args.dry_run, quiet_child=quiet,
            **_rt_kw(args))
    if args.with_bo:
        cmd_bo = [
            sys.executable, str(sens_py), "--dataset", "25d", "--mode", "bo",
            "--n-trials", str(args.bo_trials),
            "--gain-pretrain", str(pre_dir / "G_best.pth"),
        ]
        run_cmd("sensitivity_bo", cmd_bo, gpu_id=gpu_id, dry_run=args.dry_run,
                quiet_child=quiet, **_rt_kw(args))


# =============================================================================
# Phase 3: collect — 自动回填 Excel 工作簿
# =============================================================================
METHOD_NORM = {
    "zero": "No Imputation", "linear": "Linear", "knn": "Spatial KNN",
    "gain": "GAIN", "brits": "BRITS", "saits": "SAITS", "hess": "HESS",
    "biconvlstm": "BiConvLSTM-UNet", "cgan": "CGAN", "CGAN (U-Net++, TGRS'23)": "CGAN",
    "dsaunet": "DSA-UNet", "DSA-UNet (RS'23)": "DSA-UNet",
    "Ours (补全固定)": "PWGAINPRE-Separate", "Ours (联合训练)": "PWGAINPRE-Joint",
    "Ours": "PWGAINPRE-Joint",
}
HORIZON_NORM = {
    "9min": "9 min", "36min": "36 min",
    "1h": "1 h", "2h": "2 h", "3h": "3 h", "4h": "4 h", "5h": "5 h", "6h": "6 h",
    "1": "9 min", "4": "36 min", "7": "1 h", "14": "2 h", "21": "3 h", "36": "5 h",
}
ABL_NORM = {
    "baseline": "Baseline", "Baseline": "Baseline",
    "woCue": "w/o Cue", "w/o Cue": "w/o Cue",
    "woWavelet": "w/o Wavelet", "w/o Wavelet": "w/o Wavelet",
    "woKGPM": "w/o KGPM", "w/o KGPM": "w/o KGPM",
    "woJoint": "w/o Joint", "w/o Joint": "w/o Joint",
    "full": "PWGAINPRE (Full)", "Full Model": "PWGAINPRE (Full)",
}
COMP_NORM = {
    "GAIN": "GAIN", "BRITS (1-patch)": "BRITS", "BRITS": "BRITS",
    "SAITS (1-patch)": "SAITS", "SAITS": "SAITS", "HESS": "HESS",
    "BiConvLSTM-UNet": "BiConvLSTM-UNet", "CGAN": "CGAN", "DSA-UNet": "DSA-UNet",
    "PWGAINPRE-Impute (G+R)": "PWGAINPRE-Separate", "PWGAINPRE-Full (G+R+P)": "PWGAINPRE-Joint",
}


def _to_float(v):
    if v is None or str(v).strip() in ("", "NA", "nan", "None", "—"):
        return None
    try:
        return float(v)
    except ValueError:
        return None


def _read_csv_rows(path):
    if not Path(path).exists():
        return []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def task_collect(args):
    print("\n" + "=" * 78)
    print("Phase 3 [collect]: 自动汇总全部 CSV 并回填 Excel 工作簿")
    print("=" * 78)
    if args.dry_run:
        print(f"  [DRY-RUN] 将读取全部实验 CSV 并回填至 {args.excel_out}")
        return
    excel_in = Path(args.excel) if Path(args.excel).is_absolute() else (ROOT / args.excel)
    if not excel_in.exists():
        print(f"  [WARN] 未找到 Excel 模板：{excel_in}，跳过回填（可之后单独运行 --worker collect）")
        return

    import openpyxl
    wb = openpyxl.load_workbook(excel_in, data_only=False)
    stats = {f"Sheet{i}": 0 for i in range(1, 7)}

    ws1 = wb["1_补全性能_表4"]
    imp_map = {}
    for ds, base in [("NCRW", ROOT / "compare" / "outputs" / "25d"),
                     ("ERA5", ROOT / "ERA5_grid_experiment" / "compare_outputs")]:
        for r_pct in (10, 30, 50):
            for row in _read_csv_rows(base / f"table4X_completion_test_{r_pct}.csv"):
                m = METHOD_NORM.get(row.get("补全方法", "").strip())
                if m:
                    imp_map[(ds, f"{r_pct}%", m)] = (
                        _to_float(row.get("MAE")), _to_float(row.get("RMSE")),
                        _to_float(row.get("R2")), _to_float(row.get("W-HFF")),
                    )
    for r in range(5, ws1.max_row + 1):
        key = (ws1.cell(r, 1).value, ws1.cell(r, 2).value, ws1.cell(r, 3).value)
        if key in imp_map:
            for ci, val in enumerate(imp_map[key], start=5):
                if val is not None:
                    ws1.cell(r, ci).value = val
            stats["Sheet1"] += 1

    for sname, stat_k, base in [
        ("2_多步预测_NCRW_表6-8", "Sheet2", ROOT / "compare" / "outputs" / "25d"),
        ("3_多步预测_ERA5_表6-8", "Sheet3", ROOT / "ERA5_grid_experiment" / "compare_outputs"),
    ]:
        ws = wb[sname]
        fc_map = {}
        for r_pct in (10, 30, 50):
            for row in _read_csv_rows(base / f"table4Y_downstream_test_{r_pct}.csv"):
                m = METHOD_NORM.get(row.get("补全方法", "").strip())
                h = HORIZON_NORM.get(row.get("预测步长", "").strip(), row.get("预测步长", "").strip())
                if m and h:
                    fc_map[(f"{r_pct}%", h, m)] = (
                        _to_float(row.get("MAE")), _to_float(row.get("RMSE")),
                        _to_float(row.get("R2")), _to_float(row.get("W-HFF")),
                    )
        for r in range(5, ws.max_row + 1):
            key = (ws.cell(r, 2).value, ws.cell(r, 3).value, ws.cell(r, 4).value)
            if key in fc_map:
                for ci, val in enumerate(fc_map[key], start=5):
                    if val is not None:
                        ws.cell(r, ci).value = val
                stats[stat_k] += 1

    ws4 = wb["4_消融实验_表10"]
    abl_map = {}
    era5_step_map = {"1": "1 h", "2": "2 h", "4": "4 h", "6": "6 h"}
    for ds, tag, smap in [("NCRW", "25d", HORIZON_NORM), ("ERA5", "era5", era5_step_map)]:
        for row in _read_csv_rows(ROOT / "ablation_experiment" / "outputs" / f"ablation_{tag}_prediction.csv"):
            v = ABL_NORM.get(row.get("variant", "").strip()) or ABL_NORM.get(row.get("label", "").strip())
            h = smap.get(str(row.get("step", "")).strip())
            if v and h:
                abl_map[(ds, v, h)] = (
                    _to_float(row.get("mae_phys", row.get("mae"))),
                    _to_float(row.get("rmse_phys", row.get("rmse"))),
                    _to_float(row.get("r2")),
                    _to_float(row.get("whff_phys", row.get("whff"))),
                )
    for r in range(5, ws4.max_row + 1):
        key = (ws4.cell(r, 1).value, ws4.cell(r, 2).value, ws4.cell(r, 3).value)
        if key in abl_map:
            for ci, val in enumerate(abl_map[key], start=4):
                if val is not None:
                    ws4.cell(r, ci).value = val
            stats["Sheet4"] += 1

    ws5 = wb["5_模型复杂度_表5"]
    comp_map = {}
    for row in _read_csv_rows(ROOT / "complexity_table5.csv"):
        m = COMP_NORM.get(row.get("Method", "").strip())
        if m:
            comp_map[m] = (
                _to_float(row.get("Params_M")), _to_float(row.get("FLOPs_G")),
                _to_float(row.get("Inference_Latency_ms")), _to_float(row.get("Peak_VRAM_GB")),
            )
    for r in range(5, ws5.max_row + 1):
        m = ws5.cell(r, 1).value
        if m in comp_map:
            p_m, fl_g, lat, vram = comp_map[m]
            if p_m is not None: ws5.cell(r, 2).value = p_m
            if fl_g is not None: ws5.cell(r, 3).value = fl_g
            if lat is not None: ws5.cell(r, 5).value = lat
            if vram is not None: ws5.cell(r, 6).value = vram
            stats["Sheet5"] += 1

    ws6 = wb["6_参数敏感性_表13"]
    sens_param_map = {
        "预测损失权重 λ_pred": "lambda_pred",
        "联合重建权重": "lambda_rec",
        "联合小波高频权重 λ_wave": "lambda_wave",
        "联合小波高频权重": "lambda_wave",
        "输入窗口长度 Tin": "Tin_window",
    }
    sens_map = {}
    for row in _read_csv_rows(ROOT / "sensitivity_experiment" / "table13_sensitivity.csv"):
        pk = sens_param_map.get(row.get("参数", "").strip())
        pv = str(row.get("取值", "")).strip()
        if pk and pv:
            p_mae_k = next((k for k in row if k.startswith("预测MAE")), "预测MAE(step1)")
            p_rmse_k = next((k for k in row if k.startswith("预测RMSE")), "预测RMSE(step1)")
            p_r2_k = next((k for k in row if k.startswith("预测R2")), "预测R2(step1)")
            p_whff_k = next((k for k in row if k.startswith("预测W-HFF")), "预测W-HFF(step1)")
            sens_map[(pk, pv)] = (
                _to_float(row.get("补全MAE")), _to_float(row.get("补全RMSE")),
                _to_float(row.get(p_mae_k)), _to_float(row.get(p_rmse_k)),
                _to_float(row.get(p_r2_k)), _to_float(row.get(p_whff_k)),
            )
    for r in range(5, ws6.max_row + 1):
        key = (str(ws6.cell(r, 1).value or "").strip(), str(ws6.cell(r, 2).value or "").strip())
        if key in sens_map:
            for ci, val in enumerate(sens_map[key], start=4):
                if val is not None:
                    ws6.cell(r, ci).value = val
            stats["Sheet6"] += 1

    excel_out = Path(args.excel_out) if Path(args.excel_out).is_absolute() else (ROOT / args.excel_out)
    wb.save(excel_out)
    print(f"✅ 已生成回填后的 Excel 工作簿：{excel_out}")
    print("   各工作表已自动回填行数：", stats)


# =============================================================================
# 预设 Worker 流水线（均已保证彼此零目录/文件冲突）
# =============================================================================
def run_worker_plan(worker_name, args, gpu_id, quiet=False):
    if worker_name == "phase0":
        task_verify(args, gpu_id, quiet=quiet)
        task_complexity(args, gpu_id, quiet=quiet)
    elif worker_name == "wave1_gpu0":
        # 写入：outputs_single_v/*_25d* (主模型 + abl_baseline/woCue)
        task_ncrw_ours(args, gpu_id, quiet=quiet)
        task_ncrw_ablation_part(args, gpu_id, "baseline,woCue", reuse_main=False, run_summary=False, quiet=quiet)
    elif worker_name == "wave1_gpu1":
        # 写入：compare/outputs/25d/* + ERA5_grid_experiment/{outputs_single_v,compare_outputs}/*
        task_ncrw_baselines(args, gpu_id, quiet=quiet)
        task_era5_ours(args, gpu_id, quiet=quiet)
        task_era5_baselines(args, gpu_id, quiet=quiet)
    elif worker_name == "wave2_gpu0":
        # 写入：compare/outputs/25d/{ours_real,table4*.csv} + outputs_single_v/*_25d_sens* + sensitivity_experiment/*
        task_ncrw_ours_eval(args, gpu_id, quiet=quiet)
        task_sensitivity(args, gpu_id, quiet=quiet)
    elif worker_name == "wave2_gpu1":
        # 写入：outputs_single_v/*_25d_abl_{woWavelet,woKGPM,full,woJoint}* + ERA5 全部评估与消融
        task_ncrw_ablation_part(args, gpu_id, "woWavelet,woKGPM,full,woJoint",
                                reuse_main=True, run_summary=True, quiet=quiet)
        task_era5_ours_eval(args, gpu_id, quiet=quiet)
        task_era5_ablation(args, gpu_id, quiet=quiet)
    elif worker_name == "all_ncrw":
        # 粗粒度双卡分跑：本卡全跑 NCRW（与 all_era5 零目录交集）
        task_ncrw_ours(args, gpu_id, quiet=quiet)
        task_ncrw_baselines(args, gpu_id, quiet=quiet)
        task_ncrw_ours_eval(args, gpu_id, quiet=quiet)
        task_ncrw_ablation_part(args, gpu_id, "full,baseline,woCue,woWavelet,woKGPM,woJoint",
                                reuse_main=True, run_summary=True, quiet=quiet)
        task_sensitivity(args, gpu_id, quiet=quiet)
    elif worker_name == "all_era5":
        # 粗粒度双卡分跑：本卡全跑 ERA5（与 all_ncrw 零目录交集）
        task_era5_ours(args, gpu_id, quiet=quiet)
        task_era5_baselines(args, gpu_id, quiet=quiet)
        task_era5_ours_eval(args, gpu_id, quiet=quiet)
        task_era5_ablation(args, gpu_id, quiet=quiet)
    elif worker_name == "bo_only":
        task_bo_only(args, gpu_id, quiet=quiet)
    elif worker_name == "collect":
        task_collect(args)
    else:
        raise ValueError(f"未知 worker: {worker_name}")


def run_parallel_wave(wave_name, gpu0, plan0, gpu1, plan1, args):
    print("\n" + "=" * 78)
    print(f"🚀 启动并发波次 [{wave_name}] | GPU {gpu0}: {plan0}  ||  GPU {gpu1}: {plan1}")
    print("   （双卡各自独立写日志至 experiment_logs/，零文件交集）")
    print("=" * 78, flush=True)

    errors = {}

    def _runner(plan_name, gid):
        try:
            run_worker_plan(plan_name, args, gid, quiet=(not args.dry_run))
        except Exception as exc:
            errors[f"GPU {gid} ({plan_name})"] = exc
            print(f"\n❌ [GPU {gid}][ERROR] {plan_name} 异常终止: {exc}", flush=True)

    t0 = threading.Thread(target=_runner, args=(plan0, gpu0), name=f"worker-gpu{gpu0}")
    t1 = threading.Thread(target=_runner, args=(plan1, gpu1), name=f"worker-gpu{gpu1}")
    t0.start()
    t1.start()
    t0.join()
    t1.join()

    if errors:
        msg = "\n".join(f"  - {k}: {v}" for k, v in errors.items())
        raise RuntimeError(f"波次 [{wave_name}] 存在失败任务：\n{msg}")
    print(f"\n✅ 并发波次 [{wave_name}] 双卡全部完成！", flush=True)


WORKERS = [
    "phase0", "wave1_gpu0", "wave1_gpu1", "wave2_gpu0", "wave2_gpu1",
    "all_ncrw", "all_era5", "bo_only", "collect",
]


def main():
    ap = argparse.ArgumentParser(description="PWGAINPRE 双显卡无冲突并行实验调度脚本")
    ap.add_argument("--gpus", default="0,1",
                    help="自动双卡模式下使用的两张卡 ID（默认 0,1）")
    ap.add_argument("--gpu", default=None,
                    help="手动单终端模式指定使用的显卡 ID（配合 --worker 使用，如 --gpu 0）")
    ap.add_argument("--worker", choices=WORKERS, default=None,
                    help="手动单终端模式运行指定流水线；不传则自动跑完 Phase0 -> Wave1 -> Wave2 -> Phase3")
    ap.add_argument("--ncrw-rates", choices=["all", "30"], default="all",
                    help="NCRW 对比缺失率：all=30/10/50%（默认），30=仅30%")
    ap.add_argument("--era5-rates", choices=["all", "30"], default="all",
                    help="ERA5 对比缺失率：all=30/10/50%（默认），30=仅30%主实验")
    ap.add_argument("--retrain-each-rate", action="store_true",
                    help="基线 10%/50% 各自重训（默认复用 30% 权重与 Ours 同口径）")
    ap.add_argument("--with-bo", action="store_true", help="敏感性阶段附带 Optuna 贝叶斯优化")
    ap.add_argument("--bo-trials", type=int, default=15, help="贝叶斯优化次数（默认 15）")
    ap.add_argument("--lambda-pred", type=float, default=0.1,
                    help="NCRW 联合训练预测损失权重（默认 0.1；BO 寻优完成后可直接填入最优值）")
    ap.add_argument("--recon-weight", type=float, default=10.0,
                    help="NCRW 联合训练重建权重（默认 10.0；BO 寻优完成后可直接填入最优值）")
    ap.add_argument("--wave-weight", type=float, default=0.1,
                    help="NCRW 联合训练高频小波权重（默认 0.1；BO 寻优完成后可直接填入最优值）")
    ap.add_argument("--threads", type=int, default=4, help="每张卡进程分配的 OMP/MKL CPU 线程数（默认 4）")
    ap.add_argument("--num-workers", type=int, default=2,
                    help="每张卡 DataLoader 的 num_workers（默认 2，防双卡内存翻倍；Windows 自动回退 0）")
    ap.add_argument("--seed", type=int, default=42, help="全局随机种子 PWGAIN_SEED（默认 42）")
    ap.add_argument("--resume", action="store_true", help="开启断点续训 PWGAIN_RESUME=1（从 joint_last.pth 继续）")
    ap.add_argument("--deterministic", action="store_true", help="开启 bit 级严格确定性（关闭 cuDNN benchmark）")
    ap.add_argument("--no-prefetch", action="store_true", help="关闭 Windows 后台线程预取（PWGAIN_PREFETCH=0）")
    ap.add_argument("--skip-phase0", action="store_true", help="自动模式下跳过 Phase 0 (verify + complexity)")
    ap.add_argument("--skip-wave1", action="store_true", help="自动模式下跳过 Wave 1")
    ap.add_argument("--skip-wave2", action="store_true", help="自动模式下跳过 Wave 2")
    ap.add_argument("--clean-stale", action="store_true", help="启动前先清理旧 bug 污染缓存")
    ap.add_argument("--smoke", action="store_true", help="轻量冒烟模式")
    ap.add_argument("--force", action="store_true", help="忽略已有输出文件，强制重跑")
    ap.add_argument("--dry-run", action="store_true", help="只打印全部双卡命令，不执行训练")
    ap.add_argument("--excel", default="PWGAINPRE_All_Figures_Data.xlsx", help="待回填 Excel 模板路径")
    ap.add_argument("--excel-out", default="PWGAINPRE_All_Figures_Data_FILLED.xlsx", help="回填输出 Excel 路径")
    args = ap.parse_args()

    t_all = time.perf_counter()

    if args.clean_stale:
        clean_stale_caches(dry_run=args.dry_run)

    # 模式 B/C：单终端手动运行指定 worker
    if args.worker:
        gid = args.gpu if args.gpu is not None else (None if args.worker == "collect" else "0")
        print("=" * 78)
        print(f"PWGAINPRE 单卡 Worker 模式 | worker={args.worker} | GPU={gid} | dry_run={args.dry_run}")
        print("=" * 78, flush=True)
        run_worker_plan(args.worker, args, gid, quiet=False)
        print(f"\n🎉 Worker [{args.worker}] 完成！耗时：{(time.perf_counter() - t_all)/60.0:.2f} min")
        return

    # 模式 A：全自动双卡波次调度
    gpu_list = [g.strip() for g in args.gpus.split(",") if g.strip()]
    if len(gpu_list) != 2:
        ap.error(f"--gpus 必须提供两张卡 ID（如 0,1），收到：{args.gpus}")
    g0, g1 = gpu_list[0], gpu_list[1]

    print("=" * 78)
    print(f"PWGAINPRE 双卡自动波次调度启动 | {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  双卡分配   : GPU {g0} + GPU {g1} | 每卡 OMP={args.threads}, num_workers={args.num_workers}")
    print(f"  缺失率     : NCRW={args.ncrw_rates} | ERA5={args.era5_rates} | BO={args.with_bo}")
    print(f"  模式       : dry_run={args.dry_run} | smoke={args.smoke} | force={args.force}")
    print("=" * 78, flush=True)

    if not args.skip_phase0:
        print("\n" + "=" * 78)
        print(f"Phase 0 [独占 GPU {g0}]: 补丁回归自检 + 表 5 复杂度基准（独占测试避免延迟干扰）")
        print("=" * 78, flush=True)
        run_worker_plan("phase0", args, g0, quiet=False)

    if not args.skip_wave1:
        run_parallel_wave("Wave 1", g0, "wave1_gpu0", g1, "wave1_gpu1", args)

    if not args.skip_wave2:
        run_parallel_wave("Wave 2", g0, "wave2_gpu0", g1, "wave2_gpu1", args)

    task_collect(args)

    print("\n" + "=" * 78)
    print(f"🎉 双卡全套实验与 Excel 回填全部完成！总耗时：{(time.perf_counter() - t_all)/60.0:.2f} min")
    print("=" * 78)


if __name__ == "__main__":
    main()
