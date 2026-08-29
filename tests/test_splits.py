import pandas as pd

from maize_yield.splits import assign_yield_class, learn_thresholds, make_primary_partition


def test_test_outcome_cannot_change_training_thresholds():
    frame = pd.DataFrame({
        "state": ["Ogun"] * 6,
        "harvest_year": [2000, 2001, 2002, 2003, 2004, 2005],
        "maize_yield_t_ha": [1, 2, 3, 4, 5, 6],
    })
    _, before = make_primary_partition(frame, (2001, 2004))
    changed = frame.copy()
    changed.loc[changed.harvest_year.isin([2001, 2004]), "maize_yield_t_ha"] = 1000
    _, after = make_primary_partition(changed, (2001, 2004))
    assert before == after


def test_thresholds_are_strictly_ordered():
    thresholds = learn_thresholds(pd.Series([1, 2, 3, 4, 5, 6]))
    assert thresholds.low_upper < thresholds.moderate_upper


def test_class_assignment_is_not_affected_by_a_filtered_series_index():
    values = pd.Series([1.0, 2.0, 3.0], index=[21, 47, 99])
    thresholds = learn_thresholds(pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
    classes = assign_yield_class(values, thresholds)
    assert list(classes.astype(str)) == ["Low", "Low", "Moderate"]
