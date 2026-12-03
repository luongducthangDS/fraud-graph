"""Replay fixed and per-window review queues with delayed outcome labels."""
import numpy as np
from sklearn.metrics import average_precision_score

from fg.train import SHUTDOWN, psi


def batch_queue(ids, scores, budget):
    """Fill at most floor(budget * window volume), using transaction ID to break ties."""
    order = np.lexsort((ids, -scores))
    selected = np.zeros(len(scores), dtype=bool)
    selected[order[:int(budget * len(scores))]] = True
    return selected


def workload_alert(selected, budget):
    """A policy band fixed before replay, expressed as a fraction of target capacity."""
    rate = selected.mean()
    if rate < budget / 2:
        return "below_band"
    if rate > 1.5 * budget:
        return "above_band"
    return "within_band"


def review_metrics(labels, selected):
    positives = labels == 1
    known = labels >= 0
    alerts = int(selected.sum())
    labeled_alerts = int((selected & known).sum())
    caught = int((selected & positives).sum())
    n_positive = int(positives.sum())
    return {
        "transactions": len(labels), "labeled": int(known.sum()), "positives": n_positive,
        "alerts": alerts, "alert_rate": alerts / len(labels), "alerts_unknown": alerts - labeled_alerts,
        "positives_caught": caught, "precision_labeled": caught / labeled_alerts if labeled_alerts else None,
        "recall_labeled": caught / n_positive if n_positive else None,
    }


def summarize_window(ids, scores, threshold, budget, reference_scores):
    """Choose entire queues and monitoring state without receiving outcome labels."""
    fixed = scores >= threshold
    batch = batch_queue(ids, scores, budget)
    return fixed, batch, {
        "workload_signal": workload_alert(fixed, budget),
        "score_psi": float(psi(reference_scores, scores)),
        "score_p50": float(np.median(scores)),
        "score_p95": float(np.quantile(scores, 0.95)),
    }


def replay_model(ids, steps, labels, scores, validation_scores, threshold, budget):
    fixed_queue, batch_review = (np.zeros(len(scores), dtype=bool) for _ in range(2))
    windows = []
    for step in np.unique(steps):
        mask = steps == step
        fixed, batch, signals = summarize_window(ids[mask], scores[mask], threshold, budget, validation_scores)
        fixed_queue[mask] = fixed
        batch_review[mask] = batch
        y, s = labels[mask], scores[mask]
        known = y >= 0
        windows.append({
            "step": int(step), **signals,
            "average_precision": float(average_precision_score(y[known], s[known])) if (y == 1).any() else None,
            "fixed": review_metrics(y, fixed), "batch": review_metrics(y, batch),
        })

    phases = {}
    for name, mask in (("before_43", steps < SHUTDOWN), ("from_43", steps >= SHUTDOWN)):
        known = mask & (labels >= 0)
        if not mask.any():
            continue
        phases[name] = {
            "average_precision": float(average_precision_score(labels[known], scores[known]))
            if (labels[known] == 1).any() else None,
            "fixed": review_metrics(labels[mask], fixed_queue[mask]),
            "batch": review_metrics(labels[mask], batch_review[mask]),
        }

    return {
        "threshold_from_validation": float(threshold),
        "validation_alert_rate": float((validation_scores >= threshold).mean()),
        "phases": phases, "windows": windows,
    }
