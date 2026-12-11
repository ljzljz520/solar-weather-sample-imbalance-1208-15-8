#!/usr/bin/env python3
"""验收脚本：在 4 核口径下回测三种摆法并核对两条硬指标。

验收项：
1. 晴雨比 19:1、8 轮、4 席位；摆法A（雨天集中一席）与摆法B（雨天均分四席）
   在 20 场留出阵雨上的峰谷综合误差，与集中训练参照之差均 < 0.03 kW；
2. 每个小模型完整训练 8 轮的墙钟时间 < 15 秒（进程绑定 4 个 CPU）。

用法：python3 scripts/verify_acceptance.py
退出码 0 表示全部通过。
"""

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# 必须在 import numpy 前固定 4 线程口径。
for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_k] = "4"

import pv_panel  # noqa: E402,F401
import numpy as np  # noqa: E402
from pv_panel import config as C  # noqa: E402
from pv_panel.data import ensure_dataset, load_library, load_showers, write_acceptance_report  # noqa: E402
from pv_panel.experiment import run_backtest  # noqa: E402


def pin_four_cores() -> dict:
    info = {"cpu_count": os.cpu_count(), "affinity_before": None, "affinity_after": None}
    try:
        before = sorted(os.sched_getaffinity(0))
        info["affinity_before"] = before
        cores = set(before[: C.BENCH_CORES])
        os.sched_setaffinity(0, cores)
        info["affinity_after"] = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError) as exc:  # 非 Linux 或沙箱禁止
        info["pin_error"] = repr(exc)
    return info


def main() -> int:
    host = pin_four_cores()
    print("=" * 72)
    print("日内出力训练面板 — 验收回测")
    print(f"时间(UTC): {datetime.now(timezone.utc).isoformat()}")
    print(f"Python {sys.version.split()[0]} | numpy {np.__version__}")
    print(f"CPU 逻辑核 {host['cpu_count']} | 绑定核 {host.get('affinity_after')}")
    print("=" * 72)

    ensure_dataset()
    lib = load_library()
    showers = load_showers()
    n_sun = int((lib["is_rain"] == 0).sum())
    n_rain = int((lib["is_rain"] == 1).sum())
    print(f"样本库: 晴 {n_sun} / 雨 {n_rain} = {n_sun // n_rain}:1；留出阵雨 {len(showers)} 场")
    assert (n_sun, n_rain) == (C.SUNNY_DAYS, C.RAINY_DAYS), "样本库不是 19:1"
    assert len(showers) == C.N_SHOWERS

    t0 = time.perf_counter()

    def progress(frac: float, stage: str) -> None:
        print(f"  [{frac * 100:5.1f}%] {stage}")

    result = run_backtest(
        lib,
        showers,
        sunny_per_rain=C.DEFAULT_SUNNY_PER_RAIN,
        epochs=C.EPOCHS,
        seats=C.N_SEATS,
        progress=progress,
    )
    wall = time.perf_counter() - t0

    print("-" * 72)
    header = f"{'摆法':<28}{'峰误差':>10}{'谷误差':>10}{'峰谷综合':>11}{'与参照差':>11}{'耗时s':>9}"
    print(header)
    central_pv = result["configs"]["central"]["metrics"]["peak_valley_err_kw"]
    for key in ("central", "rain_seat", "rain_split"):
        cfg = result["configs"][key]
        m = cfg["metrics"]
        print(
            f"{cfg['label']:<28}"
            f"{m['peak_err_kw']:>10.4f}"
            f"{m['valley_err_kw']:>10.4f}"
            f"{m['peak_valley_err_kw']:>11.4f}"
            f"{cfg['gap_vs_central_kw']:>11.2e}"
            f"{cfg['train_time_s']:>9.3f}"
        )
    print("-" * 72)
    acc = result["acceptance"]
    print(f"参照峰谷误差(20场阵雨均值): {central_pv:.6f} kW")
    print(
        f"等价性: 最大差距 {acc['max_gap_vs_central_kw']:.3e} kW "
        f"< 阈值 {C.EQUIV_GAP_KW} kW -> {'PASS' if acc['equiv_pass'] else 'FAIL'}"
    )
    print(
        f"耗时: 三次训练最长 {acc['max_train_time_s']:.3f} s "
        f"< 限 {C.TRAIN_TIME_LIMIT_S:.0f} s -> {'PASS' if acc['time_pass'] else 'FAIL'}"
    )
    print(f"回测总墙钟(含数据/评估): {wall:.2f} s")

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "host": host,
        "thread_env": {
            k: os.environ.get(k)
            for k in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
            )
        },
        "numpy_version": np.__version__,
        "params": result["params"],
        "mix": result["mix"],
        "acceptance": acc,
        "backtest_wall_s": round(wall, 3),
        "configs": {
            key: {
                "label": cfg["label"],
                "layout": cfg["layout"],
                "n_seats": cfg["n_seats"],
                "train_time_s": cfg["train_time_s"],
                "n_steps": cfg["n_steps"],
                "metrics": cfg["metrics"],
                "gap_vs_central_kw": cfg["gap_vs_central_kw"],
                "rmse_history_kw": cfg["rmse_history_kw"],
                "seat_map": cfg["seat_map"],
            }
            for key, cfg in result["configs"].items()
        },
    }
    write_acceptance_report(report)
    print(f"报告已写入: {C.REPORT_PATH}")

    if not acc["overall_pass"]:
        print("ACCEPTANCE FAIL")
        return 1
    print("ACCEPTANCE PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
