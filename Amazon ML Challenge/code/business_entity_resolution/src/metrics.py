"""
Evaluation: entity-level macro F0.5 with fine threshold search.
"""

from __future__ import annotations

from typing import Dict, Set
# pyrefly: ignore [missing-import]
import numpy as np


def f05(precision: float, recall: float) -> float:
    denom = 0.25 * precision + recall
    if denom == 0:
        return 0.0
    return 1.25 * precision * recall / denom


def entity_f05(predicted: Set[str], actual: Set[str]) -> float:
    """F0.5 for a single S1 entity."""
    if not actual and not predicted:
        return 1.0
    if not actual:
        return 0.0
    if not predicted:
        return 0.0

    tp = len(predicted & actual)
    prec = tp / len(predicted)
    rec = tp / len(actual)
    return f05(prec, rec)


def macro_f05(
    pred_map: Dict[str, Set[str]],
    gt_map: Dict[str, Set[str]],
) -> float:
    """Macro-average F0.5 over all S1 entities in gt_map."""
    scores = []
    for s1_id, actual in gt_map.items():
        scores.append(entity_f05(pred_map.get(s1_id, set()), actual))
    return float(np.mean(scores)) if scores else 0.0


def tune_threshold(
    pairs: list,
    scores: np.ndarray,
    gt_map: Dict[str, Set[str]],
    thresholds=None,
) -> float:
    """
    Find the probability threshold maximizing entity-level Macro F0.5.

    Uses a coarse search followed by a denser search around the coarse optimum.
    This is more precise than the old 0.05-only grid, while avoiding an
    excessively expensive sweep over every possible score.
    """
    if thresholds is None:
        coarse = np.linspace(0.10, 0.90, 17)
        fine = np.linspace(0.80, 0.99, 20)
        thresholds = np.unique(np.concatenate([coarse, fine]))

    best_t, best_f = 0.5, -1.0
    for t in thresholds:
        pred_map: Dict[str, Set[str]] = {}
        for (s1_id, s23_id), sc in zip(pairs, scores):
            if sc >= t:
                pred_map.setdefault(s1_id, set()).add(s23_id)

        mf = macro_f05(pred_map, gt_map)
        if mf > best_f or (mf == best_f and t > best_t):
            best_f, best_t = mf, float(t)

    return best_t
