# -*- coding: utf-8 -*-
"""参数敏感性分析（论文表 13）的统一运行入口。

对四个关键超参逐一做"单因素"网格实验（其余取默认值）：
  lambda_pred         : 预测损失权重 λ_pred（0.05 / 0.1 / 0.2 / 0.5）
  joint_recon_weight  : 联合训练重建权重（5 / 10 / 20）
  input_steps         : 输入窗口长度 Tin（24 / 36 / 48）
  multi_step          : 预测步长设置（3h 视野 / 5.3h 视野）

脚本只调用现有 main.py（joint + joint_test），不复制训练代码；不同取值通过
环境变量隔离输出目录（config.py 已支持），并统一复用同一份预训练补全权重
G_best.pth，保证唯一变量是当前扫的这一个超参。

用法（项目根，服务器）：
    python sensitivity_experiment/run_sensitivity.py --dataset 25d
    python sensitivity_experiment/run_sensitivity.py --params lambda_pred --dry-run
    python sensitivity_experiment/run_sensitivity.py --stages eval --force
"""
import argparse
import csv
import itertools
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

PARAMS = {
    "lambda_pred": {
        "label": "预测损失权重 λ_pred",
        "env_key": "PWGAIN_LAMBDA_PRED",
        "values": ["0.05", "0.1", "0.2", "0.5"],
        "default": "0.1",
    },
    "joint_recon_weight": {
        "label": "联合重建权重",
        "env_key": "PWGAIN_JOINT_RECON_WEIGHT",
        "values": ["5", "10", "20"],
        "default": "10",
    },
    "joint_wavelet_weight": {
        "label": "联合小波高频权重 λ_wave",
        "env_key": "PWGAIN_JOINT_WAVE",
        "values": ["0.01", "0.05", "0.1", "0.5", "1.0"],
        "default": "0.1",
    },
    "input_steps": {
        "label": "输入窗口长度 Tin",
        "env_key": "PWGAIN_INPUT_STEPS",
        "values": ["24", "36", "48"],
        "default": "12",
    },
    "multi_step": {
        "label": "预测步长设置",
        "env_key": "PWGAIN_MULTI_STEP",
        "values": ["1,4,7,14,21", "1,4,7,14,21,36"],
        "default": "1,4,7,14,21,36",
    },
}

# 三参联合网格寻优（--mode grid）：小波高频权重 × 重建权重 × λ_pred 的笛卡尔积。
# 默认 3×2×2=12 组，先圈出单因素敏感性锁定的"候选区"；想全扫可自行扩充 values。
GRID_SPACE = {
    "lambda_pred": {
        "label": "λ_pred",
        "env_key": "PWGAIN_LAMBDA_PRED",
        "values": ["0.1", "0.2", "0.5"],
    },
    "joint_recon_weight": {
        "label": "联合重建权重",
        "env_key": "PWGAIN_JOINT_RECON_WEIGHT",
        "values": ["10", "20"],
    },
    "joint_wavelet_weight": {
        "label": "联合小波高频权重",
        "env_key": "PWGAIN_JOINT_WAVE",
        "values": ["0.1", "0.5"],
    },
}

# 贝叶斯优化搜索空间（log10 均匀）。三参都是"倍率"性质，务必在对数尺度采样，
# 否则代理模型会浪费在高值区。范围覆盖网格候选区并向外适当扩展，允许搜到连续最优。
BO_SPACE = {
    "lambda_pred": {"low": 0.01, "high": 1.0},
    "joint_recon_weight": {"low": 2.0, "high": 50.0},
    "joint_wavelet_weight": {"low": 0.001, "high": 1.0},
}

# 与 ablation_experiment/run_ablation.py 的主口径一致（fill 输入 + 联合小波高频损失）
BASE_ENV = {
    "PYTHONUTF8": "1",
    "PYTHONIOENCODING": "utf-8",
    # [FIX P1-4] 与 config.py 及单因素默认值严格对齐（Tin=36, batch=4），避免 bo/grid 与 single 口径分裂
    "PWGAIN_INPUT_STEPS": "36",
    "PWGAIN_BATCH_SIZE": "4",
    "PWGAIN_PRED_INPUT": "fill",
    "PWGAIN_JOINT_WAVE": "0.1",
    "PWGAIN_JOINT_WAVE_HF": "1",
    "PWGAIN_CUE": "1",
    "PWGAIN_WAVELET": "1",
    "PWGAIN_KGPM": "1",
    "PWGAIN_JOINT_DETACH": "0",
    "PWGAIN_CIRCULAR": "1",
    "PWGAIN_NAFBLOCK": "1",
    "PWGAIN_AXIAL": "1",
}

CLEAN_ENV = (
    "PWGAIN_CUE", "PWGAIN_WAVELET", "PWGAIN_KGPM", "PWGAIN_JOINT_DETACH",
    "PWGAIN_EXP_TAG", "PWGAIN_GAIN_PRETRAIN", "PWGAIN_DATASET", "PWGAIN_JOINT_CKPT",
    "PWGAIN_JOINT_WAVE", "PWGAIN_JOINT_WAVE_HF", "PWGAIN_PRED_INPUT",
    "PWGAIN_LAMBDA_PRED", "PWGAIN_JOINT_RECON_WEIGHT",
    "PWGAIN_INPUT_STEPS", "PWGAIN_MULTI_STEP", "PWGAIN_BATCH_SIZE",
    "ERA5_SMOKE", "ERA5_OUTPUT_DIR", "ERA5_COMPARE_OUTPUT_DIR",
)

EXP_TAG = "sens"
CHAIN = "D"


def pretrain_dir_name(dataset):
    base = "outputs_PPNAF_AZI_34km_CIR_aztv0.02_h0.3_bot_wavelet_phy_0.1_retrain30"
    if dataset == "25d":
        base += "_25d"
    return base


def resolve_gain_pretrain(dataset):
    """定位复用的预训练补全权重：25d 主口径 → 25d 消融 full → 3 天口径。"""
    cands = [ROOT / "outputs_single_v" / pretrain_dir_name(dataset) / "G_best.pth"]
    if dataset == "25d":
        cands.append(ROOT / "outputs_single_v" / (pretrain_dir_name(dataset) + "_abl_full") / "G_best.pth")
    cands.append(ROOT / "outputs_single_v" / "outputs_PPNAF_AZI_34km_CIR_aztv0.02_h0.3_bot_wavelet_phy_0.1_retrain30" / "G_best.pth")
    for c in cands:
        if c.exists():
            return c
    return cands[0]


def build_env(param_key, value, dataset, gain_pretrain, extra_env=None):
    env = os.environ.copy()
    for key in CLEAN_ENV:
        env.pop(key, None)
    env.update(BASE_ENV)
    if dataset == "25d":
        env["PWGAIN_DATASET"] = "25d"
    env["PWGAIN_EXP_TAG"] = EXP_TAG
    env["PWGAIN_GAIN_PRETRAIN"] = str(gain_pretrain)
    for key, spec in PARAMS.items():
        env[spec["env_key"]] = value if key == param_key else spec["default"]
    if extra_env:
        env.update(extra_env)
    # CUDA_VISIBLE_DEVICES 交给终端/系统决定：脚本强行指定卡号在单卡机上会触发
    # CUDA error: invalid device ordinal。需要绑卡请在终端显式设置。
    return env


def build_grid_env(combo, dataset, gain_pretrain, extra_env=None):
    env = os.environ.copy()
    for key in CLEAN_ENV:
        env.pop(key, None)
    env.update(BASE_ENV)
    if dataset == "25d":
        env["PWGAIN_DATASET"] = "25d"
    env["PWGAIN_EXP_TAG"] = EXP_TAG
    env["PWGAIN_GAIN_PRETRAIN"] = str(gain_pretrain)
    for key, spec in GRID_SPACE.items():
        env[spec["env_key"]] = combo[key]
    if extra_env:
        env.update(extra_env)
    return env


def output_dir(env):
    """复刻 config.py 的目录拼装，用于 skip-if-exists 与汇总定位。

    拼接顺序必须与 Config._setup_paths 完全一致（任一处漏拼都会让 skip 判断
    失效、汇总读不到结果而显示全空）：
        joint_pred_Tin{Tin}_Tout{Tout}_lp{λ}_{chain}
        → _{dataset} → _{exp_tag} → _rw{重建权重} → _vfill → _wv{小波}_hf
    """
    dataset = env.get("PWGAIN_DATASET", "").strip().lower()
    chain = CHAIN
    input_steps = int(env.get("PWGAIN_INPUT_STEPS", "36"))
    lambda_pred = float(env.get("PWGAIN_LAMBDA_PRED", "0.1"))
    multi = [int(x.strip()) for x in env.get("PWGAIN_MULTI_STEP", "1,4,7,14,21,36").split(",") if x.strip()]
    pred_steps = max(multi)
    rw = float(env.get("PWGAIN_JOINT_RECON_WEIGHT", "10.0"))
    exp = env.get("PWGAIN_EXP_TAG", "").strip()

    name = f"joint_pred_Tin{input_steps}_Tout{pred_steps}_lp{lambda_pred}_{chain}"
    # config.py: dataset_tag 只认 "25d"，其余一律退回默认（目录不带后缀）
    if dataset == "25d":
        name += "_25d"
    if exp:
        name += f"_{exp}"
    if rw != 10.0:
        name += f"_rw{rw:g}"
    # config.py: PWGAIN_PRED_INPUT=fill 时追加 _vfill（且顺序在 _rw 之后、_wv 之前）
    if env.get("PWGAIN_PRED_INPUT", "").strip().lower() == "fill":
        name += "_vfill"
    wave = float(env.get("PWGAIN_JOINT_WAVE", "0") or 0)
    if wave > 0:
        name += f"_wv{wave:g}"
        if env.get("PWGAIN_JOINT_WAVE_HF", "1").strip().lower() not in ("0", "false", "no", "off"):
            name += "_hf"
    return ROOT / "outputs_single_v" / name


def skipped_if_exists(stage, env, force):
    if force:
        return False
    out = output_dir(env)
    if stage == "joint":
        return (out / "joint_best.pth").exists() or (out / "joint_last.pth").exists()
    if stage == "eval":
        return (out / f"test_{CHAIN}.npy").exists()
    return False


def run_stage(stage, env, dry_run):
    cmd = [sys.executable, str(ROOT / "main.py")]
    if stage == "joint":
        cmd += ["joint", CHAIN]
    elif stage == "eval":
        cmd += ["joint_test", CHAIN, "--no-oracle"]
    else:
        raise ValueError(f"未知 stage: {stage}")

    log_dir = ROOT / "sensitivity_experiment" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{output_dir(env).name}_{stage}.log"

    print("\n" + "=" * 78)
    print(f"[sensitivity] stage={stage} | dir={output_dir(env).name}")
    print("$ " + " ".join(cmd))
    for key in sorted(k for k in env if k.startswith("PWGAIN")):
        val = env.get(key)
        if val and val != "1" and val != "10" and val != "36":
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


def load_results(env):
    """读取评估结果 test_D.npy；不存在返回 None。"""
    p = output_dir(env) / f"test_{CHAIN}.npy"
    if not p.exists():
        return None
    return np.load(p, allow_pickle=True).item()


def load_val_mae(env):
    """读取训练日志里验证集多步平均预测 MAE 的最小值（越小越好）。

    仅当训练已正常完成（joint_best.pth 存在）时才返回有效值，避免读到中断
    训练留下的残档 csv。不存在/未完成/无有效值返回 None。
    """
    out = output_dir(env)
    if not (out / "joint_best.pth").exists():
        return None
    p = out / "training_history.csv"
    if not p.exists():
        return None
    best = None
    with open(p, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            raw = (row.get("val_mae") or "").strip()
            if not raw or raw in ("inf", "nan"):
                continue
            try:
                v = float(raw)
            except ValueError:
                continue
            if best is None or v < best:
                best = v
    return best


def _step_keys(res):
    """结果里出现的预测步长（升序）。"""
    return sorted(int(k[4:]) for k in res
                  if k.startswith("step") and k[4:].isdigit())


def avg_pred_mae(res):
    """多步平均预测 MAE（越小越好）；缺失返回 None。"""
    if not res:
        return None
    maes = [res[f"step{s}"]["mae"] for s in _step_keys(res)
            if isinstance(res.get(f"step{s}"), dict)
            and res[f"step{s}"].get("mae") is not None]
    return sum(maes) / len(maes) if maes else None


def run_bo(args, gain):
    """贝叶斯优化（Optuna TPE）：搜索小波高频/重建权重/λ_pred 最佳组合。

    目标函数 = 一组参数 → 联合训练 → 验证集多步平均预测 MAE（越小越好）。
    选参只在验证集上做，避免测试集泄露；最优组合确定后再补跑测试集评估供报告。
    已训练完成的组合通过 load_val_mae 直接复用，不重复训练。
    """
    try:
        import optuna
    except ImportError as e:
        raise SystemExit(
            "缺少 optuna，无法运行贝叶斯优化。请在服务器执行：pip install optuna\n"
            f"原始错误：{e}"
        )
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        combo_map = {}
        for key in GRID_SPACE:
            spec = BO_SPACE[key]
            v = trial.suggest_float(key, spec["low"], spec["high"], log=True)
            combo_map[key] = f"{v:.6g}"
        env = build_grid_env(combo_map, args.dataset, gain)
        val_mae = load_val_mae(env)
        if val_mae is None:
            try:
                run_stage("joint", env, dry_run=False)
                val_mae = load_val_mae(env)
            except subprocess.CalledProcessError as e:
                # 训练中途退出（如 OOM）时，若已保存 best 模型则复用其验证集结果
                val_mae = load_val_mae(env)
                if val_mae is not None:
                    print(f"[bo] 训练中途退出但已保存 best 模型，复用验证集 MAE="
                          f"{val_mae:.6f}（dir={output_dir(env).name}）")
                else:
                    print(f"[bo] 训练失败，返回 inf（dir={output_dir(env).name}）：{e}")
                    return float("inf")
        trial.set_user_attr("dir", output_dir(env).name)
        return float("inf") if val_mae is None else val_mae

    study = optuna.create_study(direction="minimize")
    print(f"[bo] Optuna TPE | n_trials={args.n_trials} | "
          f"目标=验证集多步平均预测 MAE | dataset={args.dataset}")
    study.optimize(objective, n_trials=args.n_trials)

    best = study.best_trial
    print("\n" + "=" * 78)
    print(">>> 贝叶斯优化最优组合（按验证集多步平均预测 MAE 最小）")
    print(f"    λ_pred            = {best.params['lambda_pred']:.6g}")
    print(f"    联合重建权重       = {best.params['joint_recon_weight']:.6g}")
    print(f"    联合小波高频权重   = {best.params['joint_wavelet_weight']:.6g}")
    print(f"    目标值（验证集平均 MAE） = {best.value:.6f}")
    print(f"    权重目录           = {best.user_attrs.get('dir', '')}")
    print("=" * 78)

    # 选参只在验证集上做（无测试集泄露）；最优组合确定后补跑一次测试集评估，
    # 作为论文最终报告的测试集指标。
    best_env = build_grid_env(
        {k: f"{best.params[k]:.6g}" for k in GRID_SPACE}, args.dataset, gain)
    if load_results(best_env) is None:
        print("\n[bo] 对最优组合补跑测试集评估（用于论文最终报告）...")
        try:
            run_stage("eval", best_env, dry_run=False)
        except subprocess.CalledProcessError as e:
            print(f"[bo] 最优组合测试集评估失败（dir={output_dir(best_env).name}）：{e}")
    else:
        print("\n[bo] 最优组合测试集评估结果已存在，跳过补跑")

    out_csv = ROOT / "sensitivity_experiment" / "bo_trials.csv"
    study.trials_dataframe().to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"已写入全部 trial 历史：{out_csv}")


def main():
    parser = argparse.ArgumentParser(description="PWGAIN 参数敏感性分析（表 13 + 三参组合寻优）")
    parser.add_argument("--dataset", choices=["25d", "3d"], default="25d")
    parser.add_argument("--mode", choices=["single", "grid", "bo"], default="single",
                        help="single=单因素（表13）；grid=三参网格；bo=贝叶斯优化")
    parser.add_argument("--n-trials", type=int, default=15,
                        help="[bo] 贝叶斯优化总评估次数（默认 15）")
    parser.add_argument("--params", default=",".join(PARAMS),
                        help="[single] 逗号分隔；只跑指定参数（默认全部）")
    parser.add_argument("--stages", default="joint,eval",
                        help="joint,eval；可单独执行")
    parser.add_argument("--force", action="store_true", help="忽略已有结果并重跑")
    parser.add_argument("--dry-run", action="store_true", help="只打印命令和环境，不执行")
    parser.add_argument("--gain-pretrain", default="",
                        help="复用指定 G_best.pth；缺省时按 25d→消融 full→3 天自动定位")
    parser.add_argument("--batch-size", type=int, default=0,
                        help="覆盖 PWGAIN_BATCH_SIZE；0 表示沿用 BASE_ENV 默认(2)。"
                             "长输入窗口(Tin>=24)显存不足时设为 1")
    args = parser.parse_args()

    extra_env = {}
    if args.batch_size > 0:
        extra_env["PWGAIN_BATCH_SIZE"] = str(args.batch_size)
        print(f"[sensitivity] 覆盖 PWGAIN_BATCH_SIZE={args.batch_size}")

    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    unknown_stages = [s for s in stages if s not in ("joint", "eval")]
    if unknown_stages:
        parser.error(f"未知 stage: {unknown_stages}")

    gain = Path(args.gain_pretrain) if args.gain_pretrain else resolve_gain_pretrain(args.dataset)
    gain = gain.resolve() if gain.is_absolute() else (ROOT / gain).resolve()
    if not gain.exists() and not args.dry_run:
        raise FileNotFoundError(
            f"未找到可复用的预训练补全权重：{gain}\n"
            "请先完成预训练，或用 --gain-pretrain 指定现有 G_best.pth"
        )

    print(f"[sensitivity] dataset={args.dataset} | mode={args.mode} | gain_pretrain={gain}")

    if args.mode == "bo":
        run_bo(args, gain)
        return

    if args.mode == "grid":
        grid_keys = list(GRID_SPACE)
        combos = list(itertools.product(*[GRID_SPACE[k]["values"] for k in grid_keys]))
        sizes = " × ".join(f"{GRID_SPACE[k]['label']}({len(GRID_SPACE[k]['values'])})"
                           for k in grid_keys)
        print(f"[grid] 共 {len(combos)} 组组合 = {sizes}")
        for combo in combos:
            combo_map = dict(zip(grid_keys, combo))
            env = build_grid_env(combo_map, args.dataset, gain, extra_env)
            tag = " ".join(f"{GRID_SPACE[k]['label']}={combo_map[k]}" for k in grid_keys)
            for stage in stages:
                if skipped_if_exists(stage, env, args.force):
                    print(f"[skip] {tag} {stage} 结果已存在（--force 可重跑）")
                    continue
                run_stage(stage, env, args.dry_run)
        print("\n三参组合寻优结束。汇总并排序出最佳组合：")
        print("  python sensitivity_experiment/summarize_sensitivity.py --dataset "
              f"{args.dataset} --mode grid")
    else:
        requested = [p.strip() for p in args.params.split(",") if p.strip()]
        unknown = [p for p in requested if p not in PARAMS]
        if unknown:
            parser.error(f"未知参数: {unknown}；可选 {list(PARAMS)}")
        for param_key in requested:
            spec = PARAMS[param_key]
            for value in spec["values"]:
                env = build_env(param_key, value, args.dataset, gain, extra_env)
                for stage in stages:
                    if skipped_if_exists(stage, env, args.force):
                        print(f"[skip] {param_key}={value} {stage} 结果已存在（--force 可重跑）")
                        continue
                    run_stage(stage, env, args.dry_run)
        print("\n全部单因素敏感性阶段结束。生成汇总表（表 13）：")
        print("  python sensitivity_experiment/summarize_sensitivity.py --dataset "
              f"{args.dataset}")


if __name__ == "__main__":
    main()