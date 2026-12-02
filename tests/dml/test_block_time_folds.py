import pandas as pd

from src.dml.block_time_folds import make_time_folds


def test_make_time_folds_excludes_buffer_plus_lag_purge():
    dates = list(pd.date_range("2020-01-01", periods=12, freq="D"))

    folds = make_time_folds(dates, k=3, buffer=1, lag_purge=1)
    middle = folds[1]

    assert middle["test_dates"] == dates[4:8]
    assert middle["excluded_dates"] == dates[2:4] + dates[8:10]
    assert middle["train_dates"] == dates[0:2] + dates[10:12]
    assert middle["buffer"] == 1
    assert middle["lag_purge"] == 1
    assert middle["effective_buffer"] == 2
    assert middle["n_train_dates"] == 4
    assert middle["n_test_dates"] == 4
    assert middle["n_excluded_dates"] == 4


def test_lag_purge_works_when_buffer_is_zero():
    dates = list(pd.date_range("2020-01-01", periods=10, freq="D"))

    folds = make_time_folds(dates, k=2, buffer=0, lag_purge=2)
    first = folds[0]

    assert first["test_dates"] == dates[0:5]
    assert first["excluded_dates"] == dates[5:7]
    assert first["train_dates"] == dates[7:10]
    assert first["effective_buffer"] == 2
    assert first["n_excluded_dates"] == 2


def test_make_time_folds_buffer_only_call_remains_compatible():
    dates = list(pd.date_range("2020-01-01", periods=8, freq="D"))

    folds = make_time_folds(dates, k=2, buffer=1)

    assert "train_dates" in folds[0]
    assert "test_dates" in folds[0]
    assert folds[0]["lag_purge"] == 0
    assert folds[0]["effective_buffer"] == 1
