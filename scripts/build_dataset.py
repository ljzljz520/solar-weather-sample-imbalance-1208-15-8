#!/usr/bin/env python3
"""生成（或校验）面板随附的站点样本库与 20 场留出阵雨片段。

用法：python3 scripts/build_dataset.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pv_panel  # noqa: E402,F401  # 注入 .vendor 并设置线程口径
from pv_panel import config as C  # noqa: E402
from pv_panel.data import generate_library, generate_showers  # noqa: E402


def main() -> int:
    lib = generate_library(C.LIBRARY_PATH)
    showers = generate_showers(C.SHOWER_PATH)
    n_sun = int((lib["is_rain"] == 0).sum())
    n_rain = int((lib["is_rain"] == 1).sum())
    print(f"样本库: {C.LIBRARY_PATH}")
    print(f"  天样本 {n_sun + n_rain} 条 = 晴 {n_sun} / 雨 {n_rain}，晴雨比 {n_sun // n_rain}:1")
    print(f"  时间网格 {C.T_POINTS} 点/天，步长 {C.DT_MINUTES} 分钟，特征 {C.N_FEATURES} 维")
    print(f"阵雨片段: {C.SHOWER_PATH}，共 {len(showers)} 场（留出，不参与训练）")
    total_points = sum(s["length"] for s in showers)
    print(f"  片段总点数 {total_points}，单场长度 {min(s['length'] for s in showers)}~"
          f"{max(s['length'] for s in showers)} 点")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
