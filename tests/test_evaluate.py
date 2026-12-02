import numpy as np
import pandas as pd

from fg.evaluate import incoming_topology, summarize, threshold_at_budget


def test_inputs_do_not_depend_on_descendants():
    nodes = pd.DataFrame({"txId": [10, 20, 30]})
    prefix = pd.DataFrame({"txId1": [10], "txId2": [20]})
    extended = pd.DataFrame({"txId1": [10, 20], "txId2": [20, 30]})
    first = incoming_topology(nodes, prefix)
    later = incoming_topology(nodes, extended)
    pd.testing.assert_frame_equal(first.iloc[:2], later.iloc[:2])
    assert later.loc[2, "parent_input_mean"] == 1


def test_validation_budget_keeps_score_ties_together():
    scores = np.array([0.1, 0.3, 0.3, 0.9])
    threshold = threshold_at_budget(scores, 0.5)
    assert threshold == 0.9
    assert int((scores >= threshold).sum()) == 1


def test_alert_rate_includes_unknowns_without_counting_them_as_false_positives():
    labels = np.array([-1, 1, 0, 1])
    measured = summarize(labels, np.array([0.9, 0.8, 0.7, 0.1]), 0.75)
    assert measured["alert_rate"] == 0.5 and measured["alerts_unknown"] == 1
    assert measured["precision_labeled"] == 1 and measured["recall_labeled"] == 0.5
