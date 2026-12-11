"""日内出力训练面板。

模块划分：
- config: 路径与固定口径（96 点/天、19:1 样本库、20 场阵雨、4 席位、8 轮）
- data: 站点光伏曲线样本库生成 / 加载、晴雨配比采样、20 场留出阵雨片段
- model: 纯 NumPy 小 MLP 与 Adam
- experiment: 集中参照 / 雨天集中席位 / 雨天均分席位三种摆法的同步聚合回测
- server: 零第三方依赖的 stdlib HTTP 面板与 API
"""

import os as _os
import sys as _sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parent.parent
_VENDOR = _ROOT / ".vendor"
if _VENDOR.is_dir() and str(_VENDOR) not in _sys.path:
    _sys.path.insert(0, str(_VENDOR))

# 4 核口径：BLAS / OpenMP 线程上限 4（允许外部环境覆盖）。
for _key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    _os.environ.setdefault(_key, "4")

__version__ = "1.0.0"
