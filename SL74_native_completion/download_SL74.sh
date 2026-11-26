#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python}"
URL="https://zenodo.org/records/4674773/files/level1_SL74.zip?download=1"
RAW_PARENT="${SL74_RAW_PARENT:-$ROOT/dataset/level1_SL74}"
ZIP_PATH="${SL74_ZIP_PATH:-$ROOT/dataset/level1_SL74.zip}"
RAW_SRC="$RAW_PARENT/level1/SL74_l1"

mkdir -p "$RAW_PARENT" "$(dirname "$ZIP_PATH")"

if "$PYTHON" -c 'import pathlib,sys; p=pathlib.Path(sys.argv[1]); sys.exit(0 if any(p.glob("*/SL74_ppi3_l1_*.nc")) else 1)' "$RAW_SRC"; then
  echo "SL74原始数据已存在：$RAW_SRC"
  exit 0
fi

echo "下载SL74：$URL"
if command -v curl >/dev/null 2>&1; then
  curl -L --fail --retry 3 --retry-delay 5 -C - "$URL" -o "$ZIP_PATH"
elif command -v wget >/dev/null 2>&1; then
  wget -c "$URL" -O "$ZIP_PATH"
else
  echo "需要curl或wget下载数据。" >&2
  exit 1
fi

"$PYTHON" - "$ZIP_PATH" "$RAW_PARENT" "$RAW_SRC" <<'PY'
from pathlib import Path
import sys
import zipfile

zip_path = Path(sys.argv[1])
raw_parent = Path(sys.argv[2]).resolve()
raw_src = Path(sys.argv[3])
with zipfile.ZipFile(zip_path) as archive:
    bad = archive.testzip()
    if bad is not None:
        raise RuntimeError(f"压缩包损坏：{bad}；请删除zip后重新下载")
    root = raw_parent.resolve()
    for info in archive.infolist():
        target = (raw_parent / info.filename).resolve()
        if target != root and root not in target.parents:
            raise RuntimeError(f"压缩包包含越界路径：{info.filename}")
    archive.extractall(raw_parent)
files = list(raw_src.glob("*/SL74_ppi3_l1_*.nc"))
if not files:
    raise RuntimeError(f"解压后未在 {raw_src} 找到SL74 NetCDF，请检查压缩包目录结构")
print(f"SL74准备完成：{len(files)} 个NetCDF文件，目录={raw_src}")
PY

echo "下一步：python \"$ROOT/preprocess_native.py\" --src \"$RAW_SRC\""
