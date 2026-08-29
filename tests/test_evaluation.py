import numpy as np

from maize_yield.evaluation import classification_metrics, cluster_bootstrap_indices


def test_classification_metrics_include_requested_outputs():
    y_true = np.array([0, 0, 1, 1, 2, 2])
    probability = np.array([
        [.8, .1, .1], [.7, .2, .1], [.1, .8, .1], [.2, .7, .1], [.1, .2, .7], [.1, .1, .8]
    ])
    y_pred = probability.argmax(axis=1)
    overall, per_class = classification_metrics(y_true, y_pred, probability)
    for key in ["precision_macro", "recall_macro", "f1_macro", "roc_auc_macro_ovr", "average_precision_macro"]:
        assert key in overall
        assert overall[key] == 1.0
    assert set(per_class["class_code"]) == {0, 1, 2}


def test_cluster_bootstrap_keeps_all_rows_from_each_sampled_year_together():
    groups = np.array([2000, 2000, 2001, 2001, 2001, 2002])
    samples = cluster_bootstrap_indices(groups, replicates=10, random_state=7)
    for indices in samples:
        for year in np.unique(groups):
            count = int((groups[indices] == year).sum())
            original = int((groups == year).sum())
            assert count % original == 0

