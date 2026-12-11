"""纯 NumPy 小型 MLP（6 -> 48 -> 48 -> 1）与 Adam。

训练目标在标准化空间计算；bundle 自带标准化统计，预测时还原到 kW。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import config as C


class SmallMLP:
    def __init__(
        self,
        n_features: int = C.N_FEATURES,
        hidden: tuple[int, ...] = C.HIDDEN,
        seed: int = C.SEED_MODEL,
    ) -> None:
        rng = np.random.default_rng(seed)
        sizes = (n_features,) + tuple(hidden) + (1,)
        self.sizes = sizes
        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        for i in range(len(sizes) - 1):
            fan_in = sizes[i]
            w = rng.normal(0.0, np.sqrt(2.0 / fan_in), size=(fan_in, sizes[i + 1]))
            self.weights.append(w)
            self.biases.append(np.zeros(sizes[i + 1], dtype=np.float64))
        self._init_adam_state()

    def _init_adam_state(self) -> None:
        self.m_w = [np.zeros_like(w) for w in self.weights]
        self.v_w = [np.zeros_like(w) for w in self.weights]
        self.m_b = [np.zeros_like(b) for b in self.biases]
        self.v_b = [np.zeros_like(b) for b in self.biases]
        self.adam_t = 0

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
        """返回输出（形状 N）、各层输入激活 acts[0]=X、各隐藏层预激活 zs。"""
        acts = [x]
        zs: list[np.ndarray] = []
        a = x
        last = len(self.weights) - 1
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            z = a @ w + b
            zs.append(z)
            if i < last:
                a = np.maximum(z, 0.0)
            else:
                a = z
            acts.append(a)
        return a.reshape(-1), acts, zs

    def gradients(
        self, x: np.ndarray, y_std: np.ndarray
    ) -> tuple[list[np.ndarray], list[np.ndarray], float]:
        """标准化目标 y_std 下的 MSE 均值梯度，同时返回该批 MSE。"""
        pred, acts, zs = self.forward(x)
        n = max(1, x.shape[0])
        mse = float(np.mean((pred - y_std) ** 2))
        dz = (2.0 * (pred - y_std))[:, None] / n
        grad_w: list[np.ndarray] = [None] * len(self.weights)  # type: ignore[list-item]
        grad_b: list[np.ndarray] = [None] * len(self.biases)  # type: ignore[list-item]
        for i in range(len(self.weights) - 1, -1, -1):
            grad_w[i] = acts[i].T @ dz
            grad_b[i] = dz.sum(axis=0)
            if i > 0:
                dz = (dz @ self.weights[i].T) * (zs[i - 1] > 0.0)
        return grad_w, grad_b, mse

    def adam_step(
        self,
        grad_w: list[np.ndarray],
        grad_b: list[np.ndarray],
        lr: float = C.LR,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        self.adam_t += 1
        t = self.adam_t
        bc1 = 1.0 - beta1**t
        bc2 = 1.0 - beta2**t
        for i in range(len(self.weights)):
            self.m_w[i] = beta1 * self.m_w[i] + (1.0 - beta1) * grad_w[i]
            self.v_w[i] = beta2 * self.v_w[i] + (1.0 - beta2) * grad_w[i] ** 2
            mhat = self.m_w[i] / bc1
            vhat = self.v_w[i] / bc2
            self.weights[i] -= lr * mhat / (np.sqrt(vhat) + eps)

            self.m_b[i] = beta1 * self.m_b[i] + (1.0 - beta1) * grad_b[i]
            self.v_b[i] = beta2 * self.v_b[i] + (1.0 - beta2) * grad_b[i] ** 2
            mhat_b = self.m_b[i] / bc1
            vhat_b = self.v_b[i] / bc2
            self.biases[i] -= lr * mhat_b / (np.sqrt(vhat_b) + eps)


@dataclass
class NormStats:
    x_mean: np.ndarray
    x_std: np.ndarray
    y_mean: float
    y_std: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "x_mean": self.x_mean.tolist(),
            "x_std": self.x_std.tolist(),
            "y_mean": float(self.y_mean),
            "y_std": float(self.y_std),
        }


@dataclass
class TrainedBundle:
    model: SmallMLP
    norm: NormStats
    layout: str
    loss_history: list[float] = field(default_factory=list)
    rmse_history_kw: list[float] = field(default_factory=list)
    train_time_s: float = 0.0
    n_steps: int = 0

    def predict_kw(self, x_raw: np.ndarray) -> np.ndarray:
        x = (x_raw - self.norm.x_mean) / self.norm.x_std
        pred_std, _, _ = self.model.forward(x)
        return pred_std * self.norm.y_std + self.norm.y_mean


def compute_norm(x_days: np.ndarray, y_days: np.ndarray) -> NormStats:
    """x_days: (M,T,F), y_days: (M,T)。标准化统计只在本配比 mix 上算一次。"""
    x_rows = x_days.reshape(-1, x_days.shape[-1])
    y_rows = y_days.reshape(-1)
    x_mean = x_rows.mean(axis=0)
    x_std = x_rows.std(axis=0)
    x_std[x_std < 1e-6] = 1.0
    y_mean = float(y_rows.mean())
    y_std = float(y_rows.std())
    if y_std < 1e-6:
        y_std = 1.0
    return NormStats(x_mean=x_mean, x_std=x_std, y_mean=y_mean, y_std=y_std)


def segment_metrics(pred_kw: np.ndarray, true_kw: np.ndarray) -> dict[str, float]:
    """单段曲线的峰谷误差与常规误差（单位 kW）。"""
    peak_true = float(true_kw.max())
    peak_pred = float(pred_kw.max())
    valley_true = float(true_kw.min())
    valley_pred = float(pred_kw.min())
    err = pred_kw - true_kw
    return {
        "peak_true_kw": peak_true,
        "peak_pred_kw": peak_pred,
        "valley_true_kw": valley_true,
        "valley_pred_kw": valley_pred,
        "peak_err_kw": abs(peak_pred - peak_true),
        "valley_err_kw": abs(valley_pred - valley_true),
        "peak_valley_err_kw": 0.5 * (abs(peak_pred - peak_true) + abs(valley_pred - valley_true)),
        "rmse_kw": float(np.sqrt(np.mean(err**2))),
        "mae_kw": float(np.mean(np.abs(err))),
    }


def aggregate_segment_metrics(
    preds: list[np.ndarray], segments: list[dict[str, Any]]
) -> dict[str, float]:
    per = [segment_metrics(p, seg["y"]) for p, seg in zip(preds, segments)]
    keys = ("peak_err_kw", "valley_err_kw", "peak_valley_err_kw", "rmse_kw", "mae_kw")
    out = {k: float(np.mean([m[k] for m in per])) for k in keys}
    out["n_segments"] = float(len(segments))
    out["max_segment_pv_err_kw"] = float(max(m["peak_valley_err_kw"] for m in per))
    return out
