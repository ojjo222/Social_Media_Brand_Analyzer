from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence
import numpy as np
from scipy.optimize import minimize


def softmax_logits(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Compute numerically stable softmax over temperature-scaled logits."""
    if temperature <= 0.0:
        raise ValueError("Temperature must be strictly positive.")
    scaled = np.asarray(logits, dtype=np.float64) / float(temperature)
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)


def compute_brier_score(probs: np.ndarray, y_true: np.ndarray) -> float:
    """Compute multiclass Brier score: mean squared error across class probability vectors."""
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    n_samples, n_classes = probs.shape
    one_hot = np.zeros((n_samples, n_classes), dtype=np.float64)
    one_hot[np.arange(n_samples), y_true] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def compute_nll(probs: np.ndarray, y_true: np.ndarray, eps: float = 1e-12) -> float:
    """Compute multiclass negative log-likelihood."""
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    p_true = np.clip(probs[np.arange(len(y_true)), y_true], eps, 1.0)
    return float(-np.mean(np.log(p_true)))


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> Dict[str, Any]:
    """Compute Expected Calibration Error and per-bin reliability statistics."""
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    confidences = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    accuracies = (preds == y_true).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: List[Dict[str, Any]] = []
    ece = 0.0
    mce = 0.0
    n_total = len(y_true)

    for b_idx in range(n_bins):
        low = float(bin_edges[b_idx])
        high = float(bin_edges[b_idx + 1])
        if b_idx == n_bins - 1:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences >= low) & (confidences < high)

        count = int(np.sum(mask))
        if count > 0:
            avg_conf = float(np.mean(confidences[mask]))
            avg_acc = float(np.mean(accuracies[mask]))
            gap = abs(avg_conf - avg_acc)
            ece += (count / max(n_total, 1)) * gap
            mce = max(mce, gap)
        else:
            avg_conf = None
            avg_acc = None
            gap = None

        bins.append(
            {
                "bin_lower": round(low, 2),
                "bin_upper": round(high, 2),
                "count": count,
                "fraction": round(count / max(n_total, 1), 6),
                "avg_confidence": round(avg_conf, 6) if avg_conf is not None else None,
                "empirical_accuracy": round(avg_acc, 6) if avg_acc is not None else None,
                "calibration_gap": round(gap, 6) if gap is not None else None,
            }
        )

    return {
        "ece": round(float(ece), 6),
        "mce": round(float(mce), 6),
        "accuracy": round(float(np.mean(accuracies)), 6),
        "brier_score": round(compute_brier_score(probs, y_true), 6),
        "nll": round(compute_nll(probs, y_true), 6),
        "n_bins": n_bins,
        "bins": bins,
    }


@dataclass
class TemperatureScaler:
    """Post-hoc temperature scaling fitted only on an independent calibration split."""

    temperature: float = 1.0
    fitted_on: Optional[str] = None

    def fit(self, logits: np.ndarray, y_true: np.ndarray, split_name: str, allow_unclean_split: bool = False) -> float:
        normalized = split_name.strip().lower()
        if not allow_unclean_split and normalized in {"test", "test.csv", "validation", "validation.csv"}:
            raise ValueError(
                f"Refusing to fit temperature scaling on '{split_name}': "
                "must use an independent held-out calibration dataset distinct from checkpoint-selection validation and benchmark test."
            )

        logits = np.asarray(logits, dtype=np.float64)
        y_true = np.asarray(y_true, dtype=np.int64)

        def _objective(log_t: np.ndarray) -> float:
            temp = float(np.exp(log_t[0]))
            probs = softmax_logits(logits, temperature=temp)
            return compute_nll(probs, y_true)

        res = minimize(_objective, x0=np.array([0.0]), bounds=[(-2.0, 2.5)], method="L-BFGS-B")
        self.temperature = round(float(np.exp(res.x[0])), 6)
        self.fitted_on = split_name
        return self.temperature

    def transform_probs(self, logits: np.ndarray) -> np.ndarray:
        return softmax_logits(logits, temperature=self.temperature)
