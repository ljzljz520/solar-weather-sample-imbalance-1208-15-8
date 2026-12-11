"""三种摆法的训练与回测编排。

等价性的来源（验收口径）：
1. 三种摆法使用同一份配比 mix、同一个标准化统计、同一个模型初始化种子；
2. 每个 epoch 的全局批次顺序由同一 shuffle 种子生成，与席位归属无关；
3. 每个全局批次先按席位分组计算梯度，再按各组行数加权求和后做一次 Adam 更新
   —— 与集中训练的“整批平均梯度”在数学上完全相同，差异仅来自浮点归约顺序。
"""

from __future__ import annotations

import time
from typing import Any, Callable

import numpy as np

from . import config as C
from .data import build_mix, make_seat_owners, seat_composition
from .model import SmallMLP, TrainedBundle, aggregate_segment_metrics, compute_norm

ProgressCb = Callable[[float, str], None]


def train_run(
    lib: dict[str, Any],
    mix: np.ndarray,
    layout: str,
    epochs: int = C.EPOCHS,
    seats: int = C.N_SEATS,
    batch_days: int = C.BATCH_DAYS,
    lr: float = C.LR,
    norm: Any | None = None,
    on_epoch: Callable[[int, int, float], None] | None = None,
) -> tuple[TrainedBundle, np.ndarray, int]:
    """训练一个摆法，返回 (bundle, owners, k_seats)。"""
    x_days = lib["X"][mix]
    y_days = lib["y"][mix]
    m_days = len(mix)
    t_points = C.T_POINTS
    x_flat = x_days.reshape(m_days * t_points, C.N_FEATURES)
    y_flat = y_days.reshape(m_days * t_points)

    if norm is None:
        norm = compute_norm(x_days, y_days)
    x_std_all = (x_flat - norm.x_mean) / norm.x_std
    y_std_all = (y_flat - norm.y_mean) / norm.y_std

    mix_is_rain = lib["is_rain"][mix]
    owners, k_seats = make_seat_owners(mix_is_rain, layout, seats)

    model = SmallMLP(n_features=C.N_FEATURES, hidden=C.HIDDEN, seed=C.SEED_MODEL)
    shuffle_rng = np.random.default_rng(C.SEED_BATCH)

    steps_per_epoch = (m_days + batch_days - 1) // batch_days
    total_steps = max(1, epochs * steps_per_epoch)
    warmup_steps = max(1, total_steps // 10)
    global_step = 0

    def lr_for_step(step: int) -> float:
        if step < warmup_steps:
            return lr * (0.1 + 0.9 * step / warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return lr * (0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * progress)))

    loss_history: list[float] = []
    rmse_history: list[float] = []
    n_steps = 0
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        order = shuffle_rng.permutation(m_days)
        batch_losses: list[float] = []
        for b0 in range(0, m_days, batch_days):
            batch_days_idx = order[b0 : b0 + batch_days]
            total_rows = len(batch_days_idx) * t_points
            acc_gw: list[np.ndarray] | None = None
            acc_gb: list[np.ndarray] | None = None

            for seat in range(k_seats):
                days_in_seat = batch_days_idx[owners[batch_days_idx] == seat]
                if days_in_seat.size == 0:
                    continue
                row_idx = (
                    days_in_seat[:, None] * t_points + np.arange(t_points)[None, :]
                ).reshape(-1)
                xb = x_std_all[row_idx]
                yb = y_std_all[row_idx]
                gw, gb, batch_mse = model.gradients(xb, yb)
                weight = row_idx.size / total_rows
                batch_losses.append(batch_mse * weight)
                if acc_gw is None:
                    acc_gw = [g * weight for g in gw]
                    acc_gb = [g * weight for g in gb]
                else:
                    for i in range(len(gw)):
                        acc_gw[i] += gw[i] * weight
                        acc_gb[i] += gb[i] * weight

            assert acc_gw is not None and acc_gb is not None
            model.adam_step(acc_gw, acc_gb, lr=lr_for_step(global_step))
            global_step += 1
            n_steps += 1

        epoch_loss = float(np.mean(batch_losses))
        loss_history.append(epoch_loss)

        # 每轮在全量 mix 上算一次 kW RMSE，便于面板画收敛曲线。
        pred_kw = (model.forward(x_std_all)[0] * norm.y_std + norm.y_mean)
        rmse_kw = float(np.sqrt(np.mean((pred_kw - y_flat) ** 2)))
        rmse_history.append(rmse_kw)

        if on_epoch is not None:
            on_epoch(epoch, epochs, epoch_loss)

    train_time = time.perf_counter() - t_start
    bundle = TrainedBundle(
        model=model,
        norm=norm,
        layout=layout,
        loss_history=loss_history,
        rmse_history_kw=rmse_history,
        train_time_s=train_time,
        n_steps=n_steps,
    )
    return bundle, owners, k_seats


def _predict_shower_curves(bundle: TrainedBundle, showers: list[dict[str, Any]]) -> list[np.ndarray]:
    return [bundle.predict_kw(seg["X"]) for seg in showers]


def run_backtest(
    lib: dict[str, Any],
    showers: list[dict[str, Any]],
    sunny_per_rain: int = C.DEFAULT_SUNNY_PER_RAIN,
    epochs: int = C.EPOCHS,
    seats: int = C.N_SEATS,
    progress: ProgressCb | None = None,
) -> dict[str, Any]:
    """运行三方回测，返回可直接 JSON 序列化的完整结果。"""
    mix, mix_counts = build_mix(lib, sunny_per_rain)
    norm = compute_norm(lib["X"][mix], lib["y"][mix])
    mix_is_rain = lib["is_rain"][mix]

    specs = [
        ("central", C.LAYOUT_CENTRAL, C.LAYOUT_LABELS[C.LAYOUT_CENTRAL], 1),
        ("rain_seat", C.LAYOUT_RAIN_SEAT, C.LAYOUT_LABELS[C.LAYOUT_RAIN_SEAT], seats),
        ("rain_split", C.LAYOUT_RAIN_SPLIT, C.LAYOUT_LABELS[C.LAYOUT_RAIN_SPLIT], seats),
    ]

    configs: dict[str, Any] = {}
    raw_preds: dict[str, list[np.ndarray]] = {}
    central_pv: float | None = None
    max_gap = 0.0
    max_time = 0.0

    for spec_idx, (key, layout, label, k_seats_req) in enumerate(specs):
        def _on_epoch(ep: int, total_ep: int, _loss: float, _j: int = spec_idx) -> None:
            if progress is not None:
                frac = (_j * epochs + ep) / (len(specs) * epochs)
                progress(min(frac, 0.999), f"{label}：第 {ep}/{total_ep} 轮")

        bundle, owners, k_seats = train_run(
            lib,
            mix,
            layout=layout,
            epochs=epochs,
            seats=k_seats_req if layout != C.LAYOUT_CENTRAL else seats,
            norm=norm,
            on_epoch=_on_epoch,
        )
        preds = _predict_shower_curves(bundle, showers)
        raw_preds[key] = preds
        agg = aggregate_segment_metrics(preds, showers)
        per_segment = []
        for seg, pred in zip(showers, preds):
            from .model import segment_metrics

            m = segment_metrics(pred, seg["y"])
            per_segment.append(
                {
                    "id": seg["id"],
                    "pred_kw": [round(float(v), 4) for v in pred],
                    "metrics": {k: round(v, 6) for k, v in m.items()},
                }
            )

        pv = agg["peak_valley_err_kw"]
        if key == "central":
            central_pv = pv
            gap = 0.0
        else:
            gap = abs(pv - central_pv) if central_pv is not None else 0.0
            max_gap = max(max_gap, gap)
        max_time = max(max_time, bundle.train_time_s)

        comp = seat_composition(mix_is_rain, owners, k_seats)
        configs[key] = {
            "key": key,
            "layout": layout,
            "label": label,
            "n_seats": k_seats,
            "train_time_s": round(bundle.train_time_s, 4),
            "n_steps": bundle.n_steps,
            "metrics": {k: round(v, 6) for k, v in agg.items()},
            "gap_vs_central_kw": round(gap, 8),
            "loss_history": [round(v, 6) for v in bundle.loss_history],
            "rmse_history_kw": [round(v, 4) for v in bundle.rmse_history_kw],
            "seat_map": comp,
            "segments": per_segment,
        }
        if progress is not None:
            progress((spec_idx + 1) / len(specs), f"{label} 完成")

    assert central_pv is not None
    curve_diff_by_layout: dict[str, float] = {}
    central_preds = raw_preds["central"]
    for key in ("rain_seat", "rain_split"):
        diff = max(
            float(np.max(np.abs(pc - pk)))
            for pc, pk in zip(central_preds, raw_preds[key])
        )
        curve_diff_by_layout[key] = diff
    max_curve_diff = max(curve_diff_by_layout.values())

    equiv_pass = max_gap < C.EQUIV_GAP_KW
    time_pass = max_time < C.TRAIN_TIME_LIMIT_S
    result = {
        "params": {
            "sunny_per_rain": int(sunny_per_rain),
            "epochs": int(epochs),
            "seats": int(seats),
            "batch_days": C.BATCH_DAYS,
            "lr": C.LR,
            "hidden": list(C.HIDDEN),
            "model_seed": C.SEED_MODEL,
            "batch_seed": C.SEED_BATCH,
        },
        "mix": mix_counts,
        "acceptance": {
            "metric": "20 场留出阵雨片段的峰谷综合误差（峰值误差与谷值误差的均值，单位 kW）",
            "equiv_gap_limit_kw": C.EQUIV_GAP_KW,
            "max_gap_vs_central_kw": float(max_gap),
            "max_gap_rounded_10": round(max_gap, 10),
            "curve_point_max_diff_kw": float(max_curve_diff),
            "curve_diff_by_layout": curve_diff_by_layout,
            "equiv_pass": bool(equiv_pass),
            "train_time_limit_s": C.TRAIN_TIME_LIMIT_S,
            "max_train_time_s": round(max_time, 4),
            "time_pass": bool(time_pass),
            "overall_pass": bool(equiv_pass and time_pass),
        },
        "shower_curves": [
            {
                "id": seg["id"],
                "station_id": seg["station_id"],
                "station_name": seg["station_name"],
                "start_label": seg["start_label"],
                "end_label": seg["end_label"],
                "duration_min": seg["duration_min"],
                "peak_rain": round(float(seg["peak_rain"]), 3),
                "hours_label": [
                    f"{int(round(h * 60)) // 60:02d}:{int(round(h * 60)) % 60:02d}"
                    for h in seg["hours"]
                ],
                "actual_kw": [round(float(v), 3) for v in seg["y"]],
                "rain": [round(float(v), 4) for v in seg["rain"]],
            }
            for seg in showers
        ],
        "configs": configs,
    }
    if progress is not None:
        progress(1.0, "回测完成")
    return result
