"""Audit feature availability on the Elliptic holdout.

Run: python -m fg.evaluate
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

from fg import data, graph, monitoring_replay, train

VALIDATION_START = 28
ALERT_BUDGET = 0.05
N_TREES = 200
OUTPUT = data.ROOT / "eval" / "evaluation.json"


def incoming_topology(nodes, edges):
    """Use only the inputs of a transaction and the inputs of its predecessors."""
    incoming = graph.adjacency(nodes, edges).T.tocsr()
    degree = np.asarray(incoming.sum(axis=1)).ravel()
    parent_mean, _ = graph._mean(incoming, degree[:, None])
    parent_max = np.asarray(incoming.multiply(degree[None, :]).max(axis=1).todense()).ravel()
    return pd.DataFrame({
        "input_count": degree,
        "parent_input_mean": parent_mean.ravel(),
        "parent_input_max": np.where(degree > 0, parent_max, np.nan),
    }, index=nodes.index)


def threshold_at_budget(scores, budget):
    """Largest validation queue at or below budget, including score ties."""
    unique, counts = np.unique(scores, return_counts=True)
    counts_above = np.cumsum(counts[::-1])[::-1]
    eligible = np.flatnonzero(counts_above <= int(budget * len(scores)))
    return float(unique[eligible[0]]) if len(eligible) else float(np.nextafter(unique[-1], np.inf))


def summarize(labels, scores, threshold):
    # Alert workload covers all transactions. Outcome metrics use known labels only.
    known = labels >= 0
    alert = scores >= threshold
    tp = int(np.count_nonzero(alert & (labels == 1)))
    fp = int(np.count_nonzero(alert & (labels == 0)))
    fn = int(np.count_nonzero(~alert & (labels == 1)))
    tn = int(np.count_nonzero(~alert & (labels == 0)))
    n_alert = int(alert.sum())
    return {
        "n": len(labels), "n_labeled": int(known.sum()), "n_positive": tp + fn,
        "alerts": n_alert, "alert_rate": n_alert / len(labels), "alerts_unknown": n_alert - tp - fp,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision_labeled": tp / (tp + fp) if tp + fp else None,
        "recall_labeled": tp / (tp + fn) if tp + fn else None,
        "average_precision": float(average_precision_score(labels[known], scores[known])) if tp + fn else None,
    }


def paired_step_bootstrap(labels, first, second, steps, seed, reps=1000):
    """Resample whole test steps, with the same steps for both models."""
    rng = np.random.default_rng(seed)
    blocks = [np.flatnonzero(steps == step) for step in np.unique(steps)]
    deltas = []
    for pick in rng.integers(len(blocks), size=(reps, len(blocks))):
        selected = np.concatenate([blocks[index] for index in pick])
        y = labels[selected]
        deltas.append(average_precision_score(y, second[selected]) - average_precision_score(y, first[selected]))
    return {"n_steps": len(blocks), "replicates": reps, "seed": seed,
            "percentile_95": np.quantile(deltas, [0.025, 0.975]).tolist()}


def evaluate(nodes, edges, seed=0, jobs=2, *, replay=None):
    labels = nodes["y"].to_numpy(int)
    steps = nodes["ts"].to_numpy(int)
    fit = (steps < VALIDATION_START) & (labels >= 0)
    validate = (steps >= VALIDATION_START) & (steps <= train.TRAIN_END)
    test = steps > train.TRAIN_END
    labeled_test = test & (labels >= 0)
    assert max(steps[fit]) < min(steps[validate]) <= max(steps[validate]) < min(steps[test])

    topology = incoming_topology(nodes, edges)
    # Elliptic's anonymous local fields may themselves contain derived quantities.
    local = nodes[data.LOCAL]
    inputs = {"local": local, "local_and_inputs": pd.concat([local, topology], axis=1), "inputs_only": topology}
    scores = {}
    runs = {}
    for name, features in inputs.items():
        model = train.gbm(seed=seed, n_jobs=jobs).set_params(n_estimators=N_TREES)
        model.fit(features.loc[fit], labels[fit])
        val_scores = model.predict_proba(features.loc[validate])[:, 1]
        threshold = threshold_at_budget(val_scores, ALERT_BUDGET)
        test_scores = model.predict_proba(features.loc[test])[:, 1]
        if replay is not None and name in ("local", "local_and_inputs"):
            replay[name] = monitoring_replay.replay_model(
                nodes.loc[test, "txId"].to_numpy(), steps[test], labels[test], test_scores,
                val_scores, threshold, ALERT_BUDGET,
            )
        scores[name] = test_scores[labels[test] >= 0]
        precision, recall, _ = precision_recall_curve(labels[labeled_test], scores[name])
        plot_points = np.unique(np.linspace(0, len(recall) - 1, min(512, len(recall)), dtype=int))
        blocks = {}
        for group, mask in (("steps_35_42", steps[test] < train.SHUTDOWN), ("steps_43_49", steps[test] >= train.SHUTDOWN)):
            blocks[group] = summarize(labels[test][mask], test_scores[mask], threshold)
        runs[name] = {
            "feature_count": features.shape[1], "threshold_from_validation": threshold,
            "validation": summarize(labels[validate], val_scores, threshold),
            "test": summarize(labels[test], test_scores, threshold),
            "test_slices": blocks,
            "pr_curve": {"precision": precision[plot_points].tolist(), "recall": recall[plot_points].tolist()},
        }
        print(f"{name}: AP={runs[name]['test']['average_precision']:.4f}, "
              f"test alert rate={runs[name]['test']['alert_rate']:.2%}", flush=True)

    return {
        "split": {"fit_steps": [1, VALIDATION_START - 1], "validation_steps": [VALIDATION_START, train.TRAIN_END],
                  "test_steps": [train.TRAIN_END + 1, int(steps.max())], "fit_labeled": int(fit.sum()),
                  "test_labeled": int(labeled_test.sum()), "test_positive": int(labels[labeled_test].sum())},
        "method": {"seed": seed, "n_estimators": N_TREES, "validation_alert_budget": ALERT_BUDGET},
        "models": runs,
        "paired_bootstrap_local_vs_local_and_inputs": paired_step_bootstrap(
            labels[labeled_test], scores["local"], scores["local_and_inputs"], steps[labeled_test], seed),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--monitoring-output", type=Path, help="Write the aggregate review queue replay.")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    replay = {} if args.monitoring_output else None
    report = evaluate(*data.load(), jobs=args.jobs, replay=replay)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.monitoring_output:
        monitoring = {"split": report["split"], "review_budget": ALERT_BUDGET, "models": replay}
        args.monitoring_output.parent.mkdir(parents=True, exist_ok=True)
        args.monitoring_output.write_text(json.dumps(monitoring, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
