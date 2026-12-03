import numpy as np

from fg.monitoring_replay import batch_queue, replay_model, workload_alert


def test_batch_capacity_and_ties_are_independent_of_row_order():
    ids = np.array([24, 11, 4, 30, 20])
    scores = np.array([.8, .8, .4, .9, .1])
    selected = batch_queue(ids, scores, .4)
    assert set(ids[selected]) == {11, 30}
    assert set(ids[::-1][batch_queue(ids[::-1], scores[::-1], .4)]) == {11, 30}
    assert not batch_queue(ids, scores, .05).any()


def test_replay_leaves_queues_and_signals_unchanged_when_labels_change():
    ids = np.arange(8)
    steps = np.repeat([42, 43], 4)
    labels = np.array([-1, 1, 0, 1, 0, 1, -1, 0])
    scores = np.array([.95, .8, .3, .2, .4, .45, .3, .2])
    validation = np.linspace(0, 1, 30)
    first = replay_model(ids, steps, labels, scores, validation, .9, .25)
    flipped = replay_model(ids, steps, np.where(labels < 0, -1, 1 - labels), scores, validation, .9, .25)

    for orig, updated in zip(first["windows"], flipped["windows"], strict=True):
        for key in ("workload_signal", "score_psi", "score_p95"):
            assert orig[key] == updated[key]
        for policy in ("fixed", "batch"):
            assert orig[policy]["alerts"] == updated[policy]["alerts"]

    assert first["phases"]["before_43"]["fixed"]["alerts_unknown"] == 1
    assert first["phases"]["before_43"]["fixed"]["precision_labeled"] is None
    assert first["phases"]["from_43"]["fixed"]["positives_caught"] == 0
    assert first["phases"]["from_43"]["batch"]["positives_caught"] == 1


def test_workload_band_checks_both_underfill_and_overflow():
    positions = np.arange(40)
    assert workload_alert(positions < 1, .05) == "within_band"
    assert workload_alert(positions < 3, .05) == "within_band"
    assert workload_alert(positions < 4, .05) == "above_band"
    assert workload_alert(positions < 0, .05) == "below_band"
