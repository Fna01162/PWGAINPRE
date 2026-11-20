# -*- coding: utf-8 -*-
"""
data_create_csvToNpy_batch.py

把服务器上 E:\\Lidar2023数据\\{日期}\\{日期}_PPI_OUT.csv 批量转成
与现有训练集【完全同口径】的 (T, 90, 125, 9) npy。

===================================================================
为什么不能直接用 GAIN_channals9/data_create_csvToNpy_mask.py
===================================================================
那份脚本是早期 27 门版本，和现在训练用的数据集有三处不一致：

  1) 距离门数：
     它 R_COUNT=27  ->  (T, 27, 125, 9) 只覆盖 660~1440 m
     现在训练用 dataset/raw_days/{日期}_data_channals_9_3.4km.npy
     是 90 门（660~3330 m），再由 untils/split_32km.py 裁前 85 行。
     ★ 必须产 90 门、再裁 85 行，不能直接产 85 门：
       现有 85 门数据的 ch4(Range) 是 linspace(0,1,90) 的前 85 个值
       （步长 1/89），直接产 85 门会变成 linspace(0,1,85)（步长 1/84），
       几何通道口径就变了，权重复用和指标可比性都会被破坏。

  2) 方位角槽位不足 125 时的掩码：
     它只把 ch7/ch8 整体设 1.0，不足 125 个射线的空槽位会变成
     "mask=1 且风速=0"，模型会把假的 0 m/s 当真实观测去拟合。
     本脚本把空槽位的物理通道和 mask 一起置 0。

  3) 一次只能处理一个 csv，没有批量遍历 25 天。

===================================================================
口径（已逐项对齐 dataset/raw_days/*_3.4km.npy）
===================================================================
  ch0 V       原始径向速度，信号缺失保留 NaN（不填 0）
  ch1 CNR     载噪比，原样
  ch2 SW      谱宽，原样
  ch3 Skew    偏度，原样
  ch4 Range   linspace(0, 1, 90)
  ch5 sin(az) 按实际方位角值
  ch6 cos(az) 按实际方位角值
  ch7 obs_mask 1=有观测；坏射线/空槽位置 0；保留 NaN 处仍为 1（与原数据一致）
  ch8 rel_mask 同 ch7
  坏射线 73,74,75：ch0 置 0 + mask 置 0，ch1~ch3 保留真值（与原数据一致）

===================================================================
用法（在服务器上跑）
===================================================================
  # 第 1 步：先探测一天，确认列名 / 距离门数 / 俯仰角 / 每圈射线数
  python data_create_csvToNpy_batch.py probe --src "E:\\Lidar2023数据" --date 20230410

  # 第 2 步：确认无误后全量转换 25 天
  python data_create_csvToNpy_batch.py build --src "E:\\Lidar2023数据"

输出默认写到【本项目】dataset/raw_days_25d/  （与 raw_days 平级，不动原有 3 天数据）
  文件名: {日期}_data_channals_9_3.4km.npy
  想换位置: --out D:\\path\\to\\dir
"""

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

# ==================== 与现有数据集对齐的常量 ====================
R_START = 660          # 起始距离 (m)
R_STEP = 30            # 距离分辨率 (m)
R_COUNT = 90           # 距离门数（= raw_days/*_3.4km.npy，不是 27，也不是 85）
MAX_RAYS = 125         # 方位角固定槽位数
TARGET_ELEVATION = 150.0
ELEV_TOL = 0.5
BAD_RAYS = [73, 74, 75]
TIME_FMT = '%Y%m%d_%H_%M_%S%f'
SCAN_GAP = pd.Timedelta('5min')

PHYS_COLS = ['风速', '载噪比', '谱宽', '偏度']
# 仰角/方位角用哪一列，运行时可由 --elev-col / --az-col 覆盖。
# 注意：这份 2023 的 csv 里 '俯仰角值' 的实际内容是方位角(0~360)，
#       真仰角可能在 '俯仰角' 列，必须由 probe 的自动搜索来定，不能想当然。
ELEV_COL = '俯仰角值'
AZ_COL = '方位角值'
KEY_COLS = ['时间']          # 运行时重建为 [时间, 仰角列, 方位角列]

START_OFFSET = R_START // R_STEP          # = 22
R_NORM = np.linspace(0.0, 1.0, R_COUNT).astype(np.float32)


# ==================== 列名解析（兼容多种命名） ====================
def clean_cols(cols):
    """去掉 BOM / 首尾空格 / 全角空格，便于稳定匹配列名。"""
    out = []
    for c in cols:
        s = str(c).replace('\ufeff', '').replace('\u3000', ' ').strip()
        out.append(s)
    return out


def find_block_start(cols, key):
    """返回 key 所在列的位置。先精确匹配，再前缀匹配（兼容 '风速1' 这类命名）。"""
    for i, c in enumerate(cols):
        if c == key:
            return i
    for i, c in enumerate(cols):
        if c.startswith(key):
            return i
    raise KeyError(f"CSV 中找不到列 {key!r}；实际列名见下：\n{cols}")


def read_header(csv_path):
    head = pd.read_csv(csv_path, nrows=0, encoding='utf-8-sig')
    cols = clean_cols(head.columns.tolist())
    idx = {}
    for k in ['时间', ELEV_COL, AZ_COL] + PHYS_COLS:
        idx[k] = find_block_start(cols, k)
    n_gate = idx['载噪比'] - idx['风速']
    return cols, idx, n_gate

def find_csv(src_dir, date):
    """在 {src}/{date}/ 下找 {date}_PPI_*.csv，忽略大小写。"""
    day_dir = Path(src_dir) / str(date)
    if not day_dir.is_dir():
        return None
    cands = [p for p in day_dir.iterdir()
             if p.is_file() and p.suffix.lower() == '.csv' and p.name.lower().startswith(str(date).lower())]
    if not cands:
        cands = [p for p in day_dir.iterdir() if p.is_file() and p.suffix.lower() == '.csv']
    if not cands:
        return None
    # 优先选名字里带 ppi 的
    ppi = [p for p in cands if 'ppi' in p.name.lower()]
    return sorted(ppi or cands)[0]


# ==================== 读取 + 筛选 ====================
def load_layer(csv_path):
    """读 csv，解析时间，筛出目标仰角层。

    全程按【列位置】访问，不依赖中文列名：一是避开重名列 / 文本列的坑，
    二是 read_csv 的 usecols 传整数位置比传列名省内存（只读需要的列）。

    ★ 关键坑：pandas 的 usecols 返回的列顺序跟随【文件里的原始位置】，
      不是我们传给它的顺序。你的 csv 里 俯仰角值@4、方位角值@2 是逆序的，
      若不排序就会把 c1/c2 的语义颠倒（拿方位角去筛仰角）。
      所以这里先 sorted(keep_pos) 定位，再用 位置->语义 的映射改名。

    读进来后语义列名固定为：
      c_t=时间  c_el=仰角  c_az=方位角   另外 4 个物理块按 phys_rel 定位

    返回 (df_layer, phys_rel, n_gate)；phys_rel[k] = 物理通道 k 块的起始列序号。
    """
    cols, idx, n_gate = read_header(csv_path)
    if n_gate < START_OFFSET + R_COUNT:
        raise ValueError(
            f"{csv_path.name}: CSV 只有 {n_gate} 个距离门，"
            f"需要至少 {START_OFFSET + R_COUNT} 个（起始偏置 {START_OFFSET} + {R_COUNT} 门）"
        )

    t_pos, el_pos, az_pos = idx['时间'], idx[ELEV_COL], idx[AZ_COL]
    role = {t_pos: 'c_t', el_pos: 'c_el', az_pos: 'c_az'}
    keep_pos = [t_pos, el_pos, az_pos]
    block_start = {}
    for k in PHYS_COLS:
        p0 = idx[k] + START_OFFSET
        block_start[k] = p0
        keep_pos += list(range(p0, p0 + R_COUNT))

    keep_pos_sorted = sorted(keep_pos)
    pos_in_df = {p: i for i, p in enumerate(keep_pos_sorted)}   # 原始列位置 -> 读入后的列序号

    df = pd.read_csv(csv_path, encoding='utf-8-sig', usecols=keep_pos_sorted,
                     skiprows=1, header=None)
    df.columns = [f'x{i}' for i in range(df.shape[1])]
    df = df.rename(columns={f'x{pos_in_df[p]}': name for p, name in role.items()})

    phys_rel = {k: pos_in_df[block_start[k]] for k in PHYS_COLS}

    df['c_t'] = pd.to_datetime(df['c_t'], format=TIME_FMT, errors='coerce')
    df = df[df['c_t'].notna()]
    if df.empty:
        raise ValueError(f"{csv_path.name}: 时间列全部解析失败（期望格式 {TIME_FMT}）")
    df = df.sort_values('c_t').reset_index(drop=True)

    el = pd.to_numeric(df['c_el'], errors='coerce')
    df_layer = df[(el - TARGET_ELEVATION).abs() < ELEV_TOL].reset_index(drop=True)
    if df_layer.empty:
        raise ValueError(
            f"{csv_path.name}: 列 '{ELEV_COL}' 里没有≈{TARGET_ELEVATION} 的数据；"
            f"实际取值: {sorted(pd.unique(el.dropna()))[:10]}"
        )
    return df_layer, phys_rel, n_gate


def assign_scan_ids(df_layer):
    # load_layer() 用语义列名 c_t；read_diag() 返回的 df 用 c0。两种都兼容。
    tcol = 'c_t' if 'c_t' in df_layer.columns else 'c0'
    dt = df_layer[tcol].diff()
    new_scan = (dt > SCAN_GAP) | dt.isna()
    return (new_scan.cumsum() - 1).to_numpy()


# ==================== 单日转换 ====================
def build_one_day(csv_path, out_path, min_rays=100, verbose=True):
    df_layer, phys_rel, n_gate = load_layer(csv_path)
    scan_ids = assign_scan_ids(df_layer)

    t0 = time.time()
    frames = []
    n_short = n_long = 0
    ray_hist = {}

    for sid, sub in df_layer.groupby(scan_ids, sort=True):
        sub = sub.sort_values('c_az')        # c_az = 方位角
        n_ray = len(sub)
        ray_hist[n_ray] = ray_hist.get(n_ray, 0) + 1

        if n_ray < min_rays:
            n_short += 1
            continue
        if n_ray > MAX_RAYS:
            n_long += 1
            sub = sub.iloc[:MAX_RAYS]
            n_ray = MAX_RAYS

        frame = np.zeros((R_COUNT, MAX_RAYS, 9), dtype=np.float32)
        frame[:, :, 4] = R_NORM[:, None]

        az = pd.to_numeric(sub['c_az'], errors='coerce').to_numpy(dtype=np.float64)[:n_ray]
        rad = np.deg2rad(az)
        frame[:, :n_ray, 5] = np.sin(rad)[None, :]
        frame[:, :n_ray, 6] = np.cos(rad)[None, :]

        for c, key in enumerate(PHYS_COLS):
            i0 = phys_rel[key]
            block = sub.iloc[:, i0: i0 + R_COUNT].to_numpy(dtype=np.float32)
            frame[:, :n_ray, c] = block.T

        frame[:, :, 7] = 1.0
        frame[:, :, 8] = 1.0

        # 空槽位：物理通道 + 掩码一起置 0，避免出现"mask=1 的真值 0"
        if n_ray < MAX_RAYS:
            frame[:, n_ray:, :4] = 0.0
            frame[:, n_ray:, 7] = 0.0
            frame[:, n_ray:, 8] = 0.0

        for br in BAD_RAYS:
            if br < MAX_RAYS:
                frame[:, br, 0] = 0.0
                frame[:, br, 7] = 0.0
                frame[:, br, 8] = 0.0

        frames.append(frame)

    if not frames:
        print(f"  [跳过] 无有效扫描圈: {csv_path.name}")
        return None

    data = np.stack(frames, axis=0).astype(np.float32)
    np.save(out_path, data)

    if verbose:
        dt_s = time.time() - t0
        nan_rate = np.isnan(data[:, :, :, 0]).mean() * 100
        mask0 = (data[:, :, :, 7] == 0).mean() * 100
        print(f"  → {out_path.name}  shape={data.shape}  耗时 {dt_s:.1f}s")
        print(f"     扫描圈: 保留 {len(frames)} / 丢短圈 {n_short} / 截长圈 {n_long}")
        print(f"     射线数分布: {dict(sorted(ray_hist.items()))}")
        print(f"     Ch0 NaN {nan_rate:.2f}%   mask=0 {mask0:.2f}%")
    return data


# ==================== 探测模式 ====================
def read_diag(csv_path):
    """读诊断用的候选列（时间 + 4 个可能含文本的列），不筛仰角。

    返回 (df, got)：got 是实际读到的列名顺序（已按文件位置排序，保证和
    usecols 返回顺序一致），df 列名为 c0..cN，c0 固定是时间。
    """
    head_cols, idx, n_gate = read_header(csv_path)
    targets = ['时间', '方位角', '方位角值', '俯仰角', '俯仰角值']
    pairs, seen = [], set()
    for j, c in enumerate(head_cols):
        if c in targets and c not in seen:
            pairs.append((j, c))
            seen.add(c)
    pairs.sort(key=lambda t: t[0])          # 与 usecols 返回顺序对齐，避免列语义错位
    pos = [p for p, _ in pairs]
    got = [c for _, c in pairs]
    names = [f'c{k}' for k in range(len(pos))]
    df = pd.read_csv(csv_path, usecols=pos, skiprows=1, names=names)
    df['c0'] = pd.to_datetime(df['c0'], format=TIME_FMT, errors='coerce')
    return df, got


def cmd_probe(args):
    src = Path(args.src)
    date = str(args.date)
    csv_path = find_csv(src, date)
    if csv_path is None:
        print(f"[错误] 找不到 {src}\\{date}\\{date}_PPI_*.csv")
        print(f"       该目录下现有内容: {[p.name for p in (src / date).iterdir()][:10] if (src / date).is_dir() else '目录不存在'}")
        return 1

    print("=" * 68)
    print(f"探测: {csv_path}")
    print("=" * 68)

    cols, idx, n_gate = read_header(csv_path)
    print(f"\n[列结构] 共 {len(cols)} 列")
    print(f"  前 6 个列名: {cols[:6]}")
    print(f"  关键列位置: " + "  ".join(f"{k}@{v}" for k, v in idx.items()))
    print(f"\n[距离门] 推断每块距离门列数 = '载噪比'位置 - '风速'位置 = {n_gate}")
    need = START_OFFSET + R_COUNT
    print(f"  需要 {need} 个距离门（起始偏置 {START_OFFSET} + {R_COUNT} 门）"
          f" → {'✅ 够' if n_gate >= need else '❌ 不够，需下调 R_COUNT'}")

    # ---------- 列语义体检 + 自动搜索 ----------
    print("\n" + "-" * 68)
    print("[列语义体检] 每个候选列的真实内容（列名可能和内容错位）")
    print("-" * 68)
    dg, got = read_diag(csv_path)
    print(f"  总行数: {len(dg):,}")
    print(f"  时间范围: {dg['c0'].min()} ~ {dg['c0'].max()}")
    print(f"  唯一时刻数: {dg['c0'].nunique():,}")

    print(f"\n  {'列名':<10} {'非空':>9} {'基数':>9} {'min':>10} {'max':>10}  前6个取值")
    for k, cname in enumerate(got):
        if k == 0:
            continue
        raw = dg[f'c{k}']
        s = pd.to_numeric(raw, errors='coerce')
        nn_raw = int(raw.notna().sum())
        n_num = int(s.notna().sum())
        if n_num == 0:
            u = pd.unique(raw.dropna())[:6]
            print(f"  {cname:<10} {nn_raw:>9,} {'文本列':>9} {'-':>10} {'-':>10}  {list(u)}")
            continue
        u = pd.unique(s.dropna())
        print(f"  {cname:<10} {n_num:>9,} {len(u):>9,} {s.min():>10.2f} {s.max():>10.2f}  {np.round(u[:6], 2)}")

    print("\n" + "-" * 68)
    print("[自动搜索] 哪一列 + 哪个值 → 能凑出每圈≈125 射线的完整扫描")
    print("-" * 68)
    found = []
    for k, cname in enumerate(got):
        if k == 0:
            continue
        s = pd.to_numeric(dg[f'c{k}'], errors='coerce')
        u = pd.unique(s.dropna())
        if len(u) == 0:
            print(f"  {cname}: 文本列，跳过")
            continue
        if len(u) > 300:
            print(f"  {cname}: 基数 {len(u):,} > 300，跳过（不像固定仰角）")
            continue
        # 浮点记录误差会把同一仰角层拆成几个近似值（91.99 / 92.00 其实是 9.2°），
        # 而 load_layer() 是按 |x-center|<ELEV_TOL 筛的、本来就会把它们并到一起。
        # 这里也按 ELEV_TOL 聚类，避免把同一层拆成两半后误报"某层圈数少"。
        clusters = []
        for val in np.sort(u):
            if clusters and abs(val - clusters[-1][-1]) < ELEV_TOL:
                clusters[-1].append(float(val))
            else:
                clusters.append([float(val)])
        if len(clusters) != len(u):
            print(f"  {cname}: {len(u)} 种取值按 ELEV_TOL={ELEV_TOL} 聚成 {len(clusters)} 层")

        hits = 0
        for cl in clusters:
            center = float(np.mean(cl))
            sub = dg[(s - center).abs() < ELEV_TOL].sort_values('c0').reset_index(drop=True)
            if len(sub) < MAX_RAYS:
                continue
            sids = assign_scan_ids(sub)
            sizes = pd.Series(sids).value_counts()
            med = int(sizes.median())
            if med < 50:
                continue
            hits += 1
            found.append((cname, center, len(sub), len(sizes), med))
            tag = '{' + ', '.join(f'{v:g}' for v in cl) + '}'
            mark = '   ← 命中' if abs(med - MAX_RAYS) <= 5 else ''
            print(f"  {cname} {tag} → {len(sub):,} 行 / {len(sizes)} 圈 / 每圈中位 {med} 射线{mark}")
        if hits == 0:
            print(f"  {cname}: 该列没有任何层能凑出完整扫描")

    # 完整层优先挑「圈数最多」的；只看"最接近125"会误选那些被拆成两半、圈数偏少的层
    full = [t for t in found if abs(t[4] - MAX_RAYS) <= 5]
    best = sorted(full, key=lambda t: (-t[3], abs(t[4] - MAX_RAYS)))[0] if full else None
    if best:
        print(f"\n  ★ 推荐(圈数最多的完整层): --elev-col {best[0]} --elevation {best[1]:g}"
              f"   （{best[2]:,} 行 / {best[3]} 圈 / 每圈中位 {best[4]} 射线）")
        tie = [t for t in full if t[3] == best[3] and abs(t[1] - best[1]) > ELEV_TOL]
        if tie:
            vals = ', '.join(f'{t[1]:g}' for t in tie)
            print(f"     另有同样完整的层: {vals} —— 按你现有数据集对应的仰角挑，别按推荐默认走")
        elif not full:
            pass

    dt_all = dg.sort_values('c0')['c0'].diff().dt.total_seconds().dropna()   # 先排序，原始 CSV 行序并非时间序
    if len(dt_all):
        print(f"\n  排序后相邻行时间差(秒) 分位: "
              f"25%={dt_all.quantile(.25):.2f}  50%={dt_all.quantile(.5):.2f}  "
              f"75%={dt_all.quantile(.75):.2f}  95%={dt_all.quantile(.95):.1f}  max={dt_all.max():.1f}")
        print(f"  单圈判定阈值(SCAN_GAP) = {SCAN_GAP.total_seconds():.0f} 秒")

    # ---------- 用当前设置实际跑一遍 ----------
    print("\n" + "-" * 68)
    print(f"[按 列'{ELEV_COL}'={TARGET_ELEVATION} 筛选]")
    print("-" * 68)
    try:
        df_layer, phys_rel, _ = load_layer(csv_path)
    except Exception as e:
        print(f"\n[错误] {e}")
        return 1

    print(f"  筛选后行数: {len(df_layer)}")
    scan_ids = assign_scan_ids(df_layer)
    n_scan = len(np.unique(scan_ids))
    med_cur = 0
    if n_scan:
        sizes = pd.Series(scan_ids).value_counts()
        med_cur = int(sizes.median())
        print(f"  扫描圈: 共 {n_scan} 圈，每圈射线数 min={sizes.min()}  中位={med_cur}  max={sizes.max()}")
        first = df_layer[scan_ids == np.unique(scan_ids)[0]].sort_values('c_az')
        az = pd.to_numeric(first['c_az'], errors='coerce').to_numpy()
        print(f"  第1圈方位角: {np.round(az[:6], 2)} ... {np.round(az[-3:], 2)}")
    else:
        print("  扫描圈: 0 圈")

    if len(df_layer) > 0:
        print("\n  物理通道范围:")
        for k in PHYS_COLS:
            i0 = phys_rel[k]
            blk = df_layer.iloc[:, i0: i0 + R_COUNT].to_numpy(dtype=np.float32)
            print(f"    {k}: min={np.nanmin(blk):.3f}  max={np.nanmax(blk):.3f}  NaN={np.isnan(blk).mean()*100:.2f}%")

    # ---------- 结论 ----------
    print("\n" + "=" * 68)
    if med_cur and abs(med_cur - MAX_RAYS) <= 5:
        print(f"✅ 当前设置 (列'{ELEV_COL}'={TARGET_ELEVATION}) 每圈 {med_cur} 个射线，口径正常，可以跑 build")
        print(f"   直接跑: python data_create_csvToNpy_batch.py build --src \"{src}\""
              f" --elev-col {ELEV_COL} --elevation {TARGET_ELEVATION:g}")
    else:
        print(f"❌ 当前设置 (列'{ELEV_COL}'={TARGET_ELEVATION}) 每圈只有 {med_cur} 个射线，应≈{MAX_RAYS}")
        if best:
            print(f"   请改用: --elev-col {best[0]} --elevation {best[1]:g}")
            print(f"   （该组合 {best[2]:,} 行 / {best[3]} 圈 / 每圈中位 {best[4]} 射线）")
        else:
            print("   → 没有任何『列+值』能凑出完整扫描")
            print("     这份 csv 可能不是常规 PPI 网格，或导出残缺")
            print("     请把上面 [列语义体检] 那张表发我，我按实际列结构改口径")
    print("=" * 68 + "\n")
    return 0


# ==================== 批量模式 ====================
def cmd_build(args):
    src = Path(args.src)
    if args.out:
        out_dir = Path(args.out)
    else:
        # 默认落在【本项目】的 dataset/raw_days_25d/，与 raw_days 平级、不覆盖原有 3 天数据。
        # 用脚本自身位置推断项目根，脚本放在项目根目录（与 config.py 同级）即可自动对准。
        proj_root = Path(__file__).resolve().parent
        out_dir = proj_root / 'dataset' / 'raw_days_25d'
    out_dir.mkdir(parents=True, exist_ok=True)

    dates = pick_dates(src, args)

    print("=" * 68)
    print(f"源目录: {src}")
    print(f"输出目录: {out_dir}")
    print(f"待处理: {len(dates)} 天  ({dates[0]} ~ {dates[-1]})" if dates else "待处理: 0 天")
    print(f"口径: ({R_COUNT}, {MAX_RAYS}, 9)  R_COUNT={R_COUNT}  起始偏置={START_OFFSET}")
    print("=" * 68)

    ok, skipped = [], []
    t_all = time.time()
    for i, date in enumerate(dates, 1):
        print(f"\n[{i}/{len(dates)}] {date}")
        csv_path = find_csv(src, date)
        if csv_path is None:
            print("  [跳过] 未找到 csv")
            skipped.append((date, 'no-csv'))
            continue
        out_path = out_dir / f"{date}_data_channals_9_3.4km.npy"
        if out_path.exists():
            print(f"  [覆盖] 已存在，将被重写: {out_path.name}")
        try:
            data = build_one_day(csv_path, out_path, min_rays=args.min_rays)
            if data is None:
                skipped.append((date, 'no-scans'))
            else:
                ok.append((date, data.shape[0]))
        except Exception as e:
            print(f"  [错误] {type(e).__name__}: {e}")
            skipped.append((date, f'{type(e).__name__}: {e}'))

    print("\n" + "=" * 68)
    print(f"完成，总耗时 {(time.time()-t_all)/60:.1f} min")
    print(f"成功 {len(ok)} 天，共 {sum(n for _, n in ok)} 帧")
    if skipped:
        print(f"失败/跳过 {len(skipped)} 天：")
        for d, why in skipped:
            print(f"  {d}: {why}")
    print(f"\n输出在: {out_dir}")
    print("下一步：改 untils/split_32km.py 的 data_dir 指向该目录、day_files 换成这 25 天，再跑切分。")
    print("=" * 68)
    return 0 if not skipped else 2


# ==================== 时间连续性扫描 ====================
def cmd_scan(args):
    """只读时间列，打印每天观测的首末时刻与跨天间隔。

    用途：判断"前一天结尾 → 后一天开头"到底是无缝衔接还是有个大空档，
    这决定 split_32km.py 的 GAP_FRAMES 按帧数隔离够不够。
    """
    src = Path(args.src)
    dates = pick_dates(src, args)

    print("=" * 92)
    print(f"{'日期':<10} {'CSV行数':>9} {'开始':<24} {'结束':<24} {'当天跨度h':>9} {'距前一天尾(h)':>13}")
    print("=" * 92)
    prev_end = None
    rows = []
    for d in dates:
        csvs = find_csv(src, d)
        if csvs is None:
            print(f"{d:<10} {'--':>9}  找不到 {d}_PPI_*.csv")
            continue
        t = pd.read_csv(csvs, usecols=[0], skiprows=1, header=None, encoding='utf-8-sig')
        s = t.iloc[:, 0].astype(str)
        ts = pd.to_datetime(s, format=TIME_FMT, errors='coerce').dropna()
        if ts.empty:
            print(f"{d:<10} {len(s):>9,}  时间列全部解析失败")
            continue
        t0, t1 = ts.min(), ts.max()
        span = (t1 - t0).total_seconds() / 3600.0
        gap = (t0 - prev_end).total_seconds() / 3600.0 if prev_end is not None else float('nan')
        gapstr = '—' if np.isnan(gap) else f'{gap:>13.2f}'
        print(f"{d:<10} {len(ts):>9,} {str(t0):<24} {str(t1):<24} {span:>9.2f} {gapstr}")
        rows.append((d, len(ts), t0, t1, span, gap))
        prev_end = t1

    if len(rows) >= 2:
        gaps = [r[5] for r in rows[1:] if not np.isnan(r[5])]
        if gaps:
            print("-" * 92)
            # CSV 是 4 个仰角层混排，约 504 条射线 = 1 个 VCP 周期 = 单层 1 帧
            # （之前这里按「行数-1」算，把射线间隔当成了帧间隔，会得出"1 秒"的荒谬结论）
            n_cycle = np.median([r[1] for r in rows]) / 504.0
            frame_min = np.median([r[4] for r in rows]) * 60.0 / max(1.0, n_cycle)
            print(f"单层帧间隔粗估: {frame_min:.1f} 分钟"
                  f"（按 4 层 × 126 射线 = 1 周期估算；GAP_FRAMES=11 帧 ≈ {11 * frame_min:.0f} 分钟）")

            cont = [r[0] for r in rows[1:] if not np.isnan(r[5]) and r[5] < 0.05]
            brk = [(r[0], r[5]) for r in rows[1:] if not np.isnan(r[5]) and r[5] >= 0.05]
            print(f"跨天连续性: {len(cont)}/{len(gaps)} 处间隔 < 3 分钟"
                  f"（同一段连续观测、可视为无缝，这些天之间不该插隔离带）")
            if brk:
                print(f"真断档 {len(brk)} 处（滑窗绝不能跨过去，必须隔离）:")
                for d, g in brk:
                    print(f"  {d} 之前断了 {g:.2f} 小时 ≈ {g * 60 / frame_min:.0f} 帧")
    print("=" * 92 + "\n")
    return 0


def pick_dates(src, args):
    """按 --dates / --date / 自动扫描 决定要处理哪些日期。"""
    if getattr(args, 'dates', ''):
        return [s.strip() for s in str(args.dates).split(',') if s.strip()]
    if getattr(args, 'date', ''):
        return [str(args.date)]
    return sorted(d.name for d in src.iterdir()
                  if d.is_dir() and d.name.isdigit() and len(d.name) == 8)


# ==================== 入口 ====================
def main():
    ap = argparse.ArgumentParser(description='批量把 PPI csv 转成 90 门 9 通道 npy')
    ap.add_argument('mode', choices=['probe', 'build', 'scan'],
                    help='probe=探测一天; build=批量转换; scan=只查每天时间范围/跨天间隔')
    ap.add_argument('--src', required=True, help='如 E:\\Lidar2023数据')
    ap.add_argument('--out', default='', help='输出目录，默认本项目 dataset/raw_days_25d')
    ap.add_argument('--date', default='', help='只处理这一天，如 20230410')
    ap.add_argument('--dates', default='', help='指定若干天，逗号分隔；默认自动扫描 src 下 8 位数字目录')
    ap.add_argument('--min-rays', type=int, default=100, help='一圈最少射线数，低于此跳过')
    ap.add_argument('--elevation', type=float, default=150.0,
                    help="目标仰角值（默认 150）。probe 的自动搜索会告诉你该填什么")
    ap.add_argument('--elev-col', default='俯仰角值',
                    help="仰角所在列名，默认 '俯仰角值'；若列名与内容错位，用 probe 的搜索结果替换")
    ap.add_argument('--az-col', default='方位角值', help="方位角所在列名，默认 '方位角值'")
    ap.add_argument('--scan-gap-min', type=float, default=5.0,
                    help='相邻射线超过多少分钟判定为新的扫描圈，默认 5')
    args = ap.parse_args()

    global TARGET_ELEVATION, SCAN_GAP, ELEV_COL, AZ_COL
    TARGET_ELEVATION = args.elevation
    ELEV_COL = args.elev_col
    AZ_COL = args.az_col
    SCAN_GAP = pd.Timedelta(seconds=args.scan_gap_min * 60)

    if args.mode == 'probe':
        if not args.date:
            ap.error('probe 模式必须给 --date')
        return cmd_probe(args)
    if args.mode == 'scan':
        return cmd_scan(args)
    return cmd_build(args)



if __name__ == '__main__':
    sys.exit(main())
