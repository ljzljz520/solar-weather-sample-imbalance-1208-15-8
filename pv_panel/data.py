"""站点日内出力样本库与留出阵雨片段的生成、加载、配比采样。

曲线按“晴空辐照 × 云量/降雨衰减 × 波动 + 量测噪声”合成，单位千瓦（kW）。
样本库固定晴 1900 天 / 雨 100 天 = 19:1；20 场阵雨片段使用独立种子生成，
始终不进入训练库。
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from . import config as C


def hour_axis() -> np.ndarray:
    return np.asarray(C.HOURS, dtype=np.float64)


def clear_sky(hours: np.ndarray, sunrise: float, sunset: float) -> np.ndarray:
    """归一化晴空辐照包络（0..1），日出日落之间为正弦幂曲线。"""
    phase = (hours - sunrise) / (sunset - sunrise)
    x = np.clip(phase, 0.0, 1.0)
    return np.sin(np.pi * x) ** 1.25


def _smooth_noise(rng: np.random.Generator, n: int, sigma: float, width: float) -> np.ndarray:
    """高斯核平滑的随机波动，模拟云团造成的慢变闪烁。"""
    raw = rng.normal(0.0, sigma, size=n)
    if n <= 1:
        return raw
    radius = max(1, int(round(width * 2)))
    u = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (u / max(width, 0.5)) ** 2)
    kernel /= kernel.sum()
    return np.convolve(raw, kernel, mode="same")[:n]


def build_features(
    hours: np.ndarray,
    cs: np.ndarray,
    cloud: np.ndarray,
    rain: np.ndarray,
    capacity_kw: float,
) -> np.ndarray:
    return np.stack(
        (
            np.sin(2.0 * np.pi * hours / 24.0),
            np.cos(2.0 * np.pi * hours / 24.0),
            cs,
            cloud,
            rain,
            np.full_like(hours, capacity_kw / C.CAP_REF_KW),
            cs * capacity_kw,
        ),
        axis=1,
    ).astype(np.float64)


def _power_curve(
    rng: np.random.Generator,
    hours: np.ndarray,
    station: dict[str, Any],
    cloud: np.ndarray,
    rain: np.ndarray,
    tau: float,
    flicker_sigma: float,
    noise_sigma: float,
) -> np.ndarray:
    cs = clear_sky(hours, station["sunrise"], station["sunset"])
    transmission = np.clip(1.0 - 0.62 * cloud - 0.42 * rain, 0.03, 1.0)
    flicker = np.clip(1.0 + _smooth_noise(rng, len(hours), flicker_sigma, 2.0), 0.65, 1.35)
    power = station["capacity_kw"] * cs * tau * transmission * flicker
    power += rng.normal(0.0, noise_sigma, size=len(hours))
    return np.clip(power, 0.0, None)


def _build_library_day(
    rng: np.random.Generator, station: dict[str, Any], is_rain: bool
) -> tuple[np.ndarray, np.ndarray]:
    hours = hour_axis()
    cs = clear_sky(hours, station["sunrise"], station["sunset"])
    if not is_rain:
        cloud = np.clip(rng.uniform(0.02, 0.12) + _smooth_noise(rng, C.T_POINTS, 0.045, 3.0), 0.0, 0.35)
        rain = np.zeros(C.T_POINTS)
        tau = rng.uniform(0.84, 0.97)
        flicker_sigma = 0.03
        noise_sigma = 0.08
    else:
        cloud = np.clip(
            rng.uniform(0.55, 0.90) + _smooth_noise(rng, C.T_POINTS, 0.12, 6.0),
            0.35,
            1.0,
        )
        rain = np.zeros(C.T_POINTS)
        for _ in range(int(rng.integers(1, 3))):
            center = rng.uniform(20.0, 76.0)
            width = rng.uniform(3.0, 9.0)
            amp = rng.uniform(0.25, 0.80)
            u = np.arange(C.T_POINTS)
            rain += amp * np.exp(-0.5 * ((u - center) / width) ** 2)
        rain = np.clip(rain + _smooth_noise(rng, C.T_POINTS, 0.05, 2.0), 0.0, 1.0)
        tau = rng.uniform(0.90, 1.0)
        flicker_sigma = 0.09
        noise_sigma = 0.12
    y = _power_curve(rng, hours, station, cloud, rain, tau, flicker_sigma, noise_sigma)
    x = build_features(hours, cs, cloud, rain, station["capacity_kw"])
    return x, y


def generate_library(path: Path = C.LIBRARY_PATH) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(C.SEED_DATA)
    n_days = C.SUNNY_DAYS + C.RAINY_DAYS
    is_rain = np.array([0] * C.SUNNY_DAYS + [1] * C.RAINY_DAYS, dtype=np.int64)
    rng.shuffle(is_rain)
    station_idx = rng.integers(0, len(C.STATIONS), size=n_days).astype(np.int64)

    x_all = np.zeros((n_days, C.T_POINTS, C.N_FEATURES), dtype=np.float64)
    y_all = np.zeros((n_days, C.T_POINTS), dtype=np.float64)
    for i in range(n_days):
        station = C.STATIONS[int(station_idx[i])]
        x_all[i], y_all[i] = _build_library_day(rng, station, bool(is_rain[i]))

    station_ids = np.array([s["id"] for s in C.STATIONS])
    station_caps = np.array([s["capacity_kw"] for s in C.STATIONS])
    np.savez_compressed(
        path,
        X=x_all,
        y=y_all,
        is_rain=is_rain,
        station_idx=station_idx,
        hours=hour_axis(),
        station_ids=station_ids,
        station_caps=station_caps,
        sunny_count=np.int64(C.SUNNY_DAYS),
        rainy_count=np.int64(C.RAINY_DAYS),
    )
    return load_library(path)


def _clock_label(hour_value: float) -> str:
    total_min = int(round(hour_value * 60.0))
    return f"{total_min // 60:02d}:{total_min % 60:02d}"


def generate_showers(path: Path = C.SHOWER_PATH, n: int = C.N_SHOWERS) -> list[dict[str, Any]]:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(C.SEED_SHOWER)
    hours_all = hour_axis()

    x_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    rain_parts: list[np.ndarray] = []
    lengths = np.zeros(n, dtype=np.int64)
    offsets = np.zeros(n, dtype=np.int64)
    ids = []
    station_idx_arr = np.zeros(n, dtype=np.int64)
    start_hour_arr = np.zeros(n)
    duration_arr = np.zeros(n, dtype=np.int64)
    peak_rain_arr = np.zeros(n)
    start_index_arr = np.zeros(n, dtype=np.int64)

    cursor = 0
    for k in range(n):
        si = int(rng.integers(0, len(C.STATIONS)))
        station = C.STATIONS[si]
        length = int(rng.choice([6, 8, 10, 12, 16], p=[0.20, 0.25, 0.25, 0.20, 0.10]))
        start = int(rng.integers(24, 79 - length))
        u = np.arange(length, dtype=np.float64)
        center = float(rng.uniform(length * 0.30, length * 0.70))
        width = float(rng.uniform(0.8, 2.0))
        peak = float(rng.uniform(0.75, 1.00))
        pulse = peak * np.exp(-0.5 * ((u - center) / width) ** 2)
        # 阵雨偏不对称：起得快、收得略慢。
        tail = np.where(u > center, np.exp(-(u - center) / (width * 2.2)), 1.0)
        rain = np.clip(pulse * tail + _smooth_noise(rng, length, 0.03, 1.2), 0.0, 1.0)

        cloud_base = float(rng.uniform(0.10, 0.28))
        cloud = np.clip(cloud_base + 0.55 * rain + _smooth_noise(rng, length, 0.03, 1.5), 0.0, 1.0)

        seg_hours = hours_all[start : start + length]
        cs = clear_sky(seg_hours, station["sunrise"], station["sunset"])
        # 留出片段以“可由天气特征解释的阵雨脉冲”为主，随机波动收窄；
        # 效率因子与样本库同一分布口径，避免人为的分布漂移。
        y = _power_curve(
            rng,
            seg_hours,
            station,
            cloud,
            rain,
            tau=float(rng.uniform(0.86, 0.97)),
            flicker_sigma=0.035,
            noise_sigma=0.07,
        )
        x = build_features(seg_hours, cs, cloud, rain, station["capacity_kw"])

        offsets[k] = cursor
        lengths[k] = length
        cursor += length
        x_parts.append(x)
        y_parts.append(y)
        rain_parts.append(rain)

        ids.append(f"SH{k + 1:02d}")
        station_idx_arr[k] = si
        start_hour_arr[k] = float(seg_hours[0])
        duration_arr[k] = length * C.DT_MINUTES
        peak_rain_arr[k] = float(rain.max())
        start_index_arr[k] = start

    x_all = np.concatenate(x_parts, axis=0)
    y_all = np.concatenate(y_parts, axis=0)
    rain_all = np.concatenate(rain_parts, axis=0)

    np.savez_compressed(
        path,
        X=x_all,
        y=y_all,
        rain=rain_all,
        lengths=lengths,
        offsets=offsets,
        ids=np.array(ids),
        station_idx=station_idx_arr,
        start_hour=start_hour_arr,
        duration_min=duration_arr,
        peak_rain=peak_rain_arr,
        start_index=start_index_arr,
        hours=hours_all,
        station_ids=np.array([s["id"] for s in C.STATIONS]),
        station_caps=np.array([s["capacity_kw"] for s in C.STATIONS]),
    )
    return load_showers(path)


@lru_cache(maxsize=1)
def load_library(path: str | Path = C.LIBRARY_PATH) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        return generate_library(path)
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


@lru_cache(maxsize=1)
def load_showers(path: str | Path = C.SHOWER_PATH) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        generate_showers(path)
        return load_showers(path)
    with np.load(path, allow_pickle=False) as z:
        lengths = z["lengths"]
        offsets = z["offsets"]
        ids = z["ids"]
        station_idx = z["station_idx"]
        start_hour = z["start_hour"]
        duration = z["duration_min"]
        peak_rain = z["peak_rain"]
        x_all = z["X"]
        y_all = z["y"]
        rain_all = z["rain"]
        station_ids = z["station_ids"]
        segments = []
        for k in range(len(lengths)):
            lo = int(offsets[k])
            hi = lo + int(lengths[k])
            si = int(station_idx[k])
            sh = float(start_hour[k])
            length = int(lengths[k])
            segments.append(
                {
                    "id": str(ids[k]),
                    "index": k,
                    "station_id": str(station_ids[si]),
                    "station_name": C.STATIONS[si]["name"],
                    "capacity_kw": float(C.STATIONS[si]["capacity_kw"]),
                    "length": length,
                    "start_hour": sh,
                    "start_label": _clock_label(sh),
                    "end_label": _clock_label(sh + length * C.DT_MINUTES / 60.0),
                    "duration_min": int(duration[k]),
                    "peak_rain": float(peak_rain[k]),
                    "hours": hour_axis()[
                        int(round(sh * 4)) : int(round(sh * 4)) + length
                    ]
                    if abs((sh * 4) - round(sh * 4)) < 1e-9
                    else np.linspace(sh, sh + length * C.DT_MINUTES / 60.0, length),
                    "X": x_all[lo:hi],
                    "y": y_all[lo:hi],
                    "rain": rain_all[lo:hi],
                }
            )
    return segments


def ensure_dataset() -> None:
    """面板启动 / 验证脚本入口：缺库则按固定种子生成。"""
    if not C.LIBRARY_PATH.exists():
        generate_library()
    if not C.SHOWER_PATH.exists():
        generate_showers()


def build_mix(
    lib: dict[str, Any],
    sunny_per_rain: int = C.DEFAULT_SUNNY_PER_RAIN,
    seed: int = C.SEED_MIX,
) -> tuple[np.ndarray, dict[str, int]]:
    """按“晴 N : 雨 1”采样训练日索引（索引指向样本库的天维度）。

    雨天 100 天全量使用；晴天数量 = N * 100。N<=19 时无放回子采样，
    N>19 时库内晴天不足，按固定种子有放回补样（面板配比实验用途）。
    三种摆法共用同一份 mix，保证全局批次构成一致。
    """
    sunny_per_rain = int(np.clip(sunny_per_rain, 1, 40))
    rng = np.random.default_rng(seed)
    is_rain = lib["is_rain"]
    rain_idx = np.where(is_rain == 1)[0]
    sunny_idx = np.where(is_rain == 0)[0]
    n_rain = int(len(rain_idx))
    n_sunny = sunny_per_rain * n_rain
    if n_sunny <= len(sunny_idx):
        sunny_pick = rng.choice(sunny_idx, size=n_sunny, replace=False)
    else:
        sunny_pick = rng.choice(sunny_idx, size=n_sunny, replace=True)
    mix = np.concatenate([sunny_pick, rain_idx]).astype(np.int64)
    rng.shuffle(mix)
    counts = {
        "sunny_days": int(n_sunny),
        "rainy_days": n_rain,
        "total_days": int(n_sunny + n_rain),
        "sunny_per_rain": sunny_per_rain,
        "rain_fraction": n_rain / (n_sunny + n_rain),
        "sunny_oversampled": bool(n_sunny > len(sunny_idx)),
    }
    return mix, counts


def make_seat_owners(
    mix_is_rain: np.ndarray, layout: str, seats: int = C.N_SEATS
) -> tuple[np.ndarray, int]:
    """返回每个 mix 位置所属席位（0..K-1）与实际席位数 K。

    - central：全部样本在唯一集中席位。
    - rain_concentrated（摆法A）：雨天全部归席位 0；晴天轮询分摊到各席。
    - rain_even（摆法B）：雨天轮询均分各席；晴天同样轮询分摊。
    """
    m = len(mix_is_rain)
    if layout == C.LAYOUT_CENTRAL:
        return np.zeros(m, dtype=np.int64), 1
    owners = np.zeros(m, dtype=np.int64)
    rain_pos = np.where(mix_is_rain == 1)[0]
    sunny_pos = np.where(mix_is_rain == 0)[0]
    if layout == C.LAYOUT_RAIN_SEAT:
        owners[rain_pos] = 0
    elif layout == C.LAYOUT_RAIN_SPLIT:
        owners[rain_pos] = np.arange(len(rain_pos), dtype=np.int64) % seats
    else:
        raise ValueError(f"unknown layout: {layout}")
    owners[sunny_pos] = np.arange(len(sunny_pos), dtype=np.int64) % seats
    return owners, int(seats)


def seat_composition(mix_is_rain: np.ndarray, owners: np.ndarray, k_seats: int) -> list[dict[str, int]]:
    comp = []
    for s in range(k_seats):
        mask = owners == s
        rain = int(np.count_nonzero(mix_is_rain[mask] == 1))
        sunny = int(np.count_nonzero(mix_is_rain[mask] == 0))
        comp.append(
            {
                "seat": s + 1,
                "sunny_days": sunny,
                "rainy_days": rain,
                "total_days": sunny + rain,
                "row_points": (sunny + rain) * C.T_POINTS,
            }
        )
    return comp


def dataset_overview() -> dict[str, Any]:
    lib = load_library()
    showers = load_showers()
    return {
        "t_points": C.T_POINTS,
        "dt_minutes": C.DT_MINUTES,
        "sunny_days": int(C.SUNNY_DAYS),
        "rainy_days": int(C.RAINY_DAYS),
        "ratio_text": f"{C.SUNNY_DAYS // C.RAINY_DAYS}:1",
        "n_showers": len(showers),
        "stations": [
            {"id": s["id"], "name": s["name"], "capacity_kw": s["capacity_kw"]}
            for s in C.STATIONS
        ],
        "feature_names": list(C.FEATURE_NAMES),
        "default_ratio": C.DEFAULT_SUNNY_PER_RAIN,
        "epochs": C.EPOCHS,
        "seats": C.N_SEATS,
        "equiv_gap_kw": C.EQUIV_GAP_KW,
        "train_time_limit_s": C.TRAIN_TIME_LIMIT_S,
        "bench_cores": C.BENCH_CORES,
        "showers": [
            {
                "id": seg["id"],
                "station_id": seg["station_id"],
                "station_name": seg["station_name"],
                "start_label": seg["start_label"],
                "end_label": seg["end_label"],
                "duration_min": seg["duration_min"],
                "length": seg["length"],
                "peak_rain": round(seg["peak_rain"], 3),
                "actual_peak_kw": round(float(seg["y"].max()), 2),
                "actual_valley_kw": round(float(seg["y"].min()), 2),
            }
            for seg in showers
        ],
    }


def write_acceptance_report(report: dict[str, Any], path: Path = C.REPORT_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
