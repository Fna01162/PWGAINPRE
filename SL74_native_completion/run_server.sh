#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python}"
RAW_SRC="${1:-$ROOT/dataset/level1_SL74/level1/SL74_l1}"
export SL74_DATA_DIR="${SL74_DATA_DIR:-$ROOT/dataset/native_split}"

if [ ! -d "$RAW_SRC" ]; then
  echo "未找到SL74原始数据：$RAW_SRC"
  echo "先执行：bash \"$ROOT/download_SL74.sh\"，或把原始数据目录作为第一个参数传入。"
  exit 1
fi

"$PYTHON" "$ROOT/preprocess_native.py" \
  --src "$RAW_SRC" --out "$SL74_DATA_DIR" --max-scans-per-file 1

# 以下全部进入原项目实现，不在本目录重复训练或测试逻辑。
"$PYTHON" "$ROOT/main.py" train
"$PYTHON" "$ROOT/main.py" joint D
"$PYTHON" "$ROOT/main.py" joint_test D --no-oracle
"$PYTHON" "$ROOT/compare_ours_eval.py" --no-append
