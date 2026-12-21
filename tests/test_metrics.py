import math
import pytest
from regpy.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
)


def test_regression_metrics_exact():
    y_true = [3.0, -0.5, 2.0, 7.0]
    y_pred = [2.5, 0.0, 2.0, 8.0]

    # Erros: 0.5, -0.5, 0.0, -1.0 -> quadrados: 0.25, 0.25, 0.0, 1.0 -> soma = 1.5
    assert mean_squared_error(y_true, y_pred) == pytest.approx(0.375)
    assert root_mean_squared_error(y_true, y_pred) == pytest.approx(math.sqrt(0.375))
    assert mean_absolute_error(y_true, y_pred) == pytest.approx(0.5)
    assert r2_score(y_true, y_pred) == pytest.approx(0.948608137)


def test_regression_metrics_perfect():
    y = [10, 20, 30]
    assert mean_squared_error(y, y) == 0.0
    assert root_mean_squared_error(y, y) == 0.0
    assert mean_absolute_error(y, y) == 0.0
    assert r2_score(y, y) == 1.0


def test_r2_constant_y_true_raises():
    with pytest.raises(ValueError, match="undefined"):
        r2_score([5, 5, 5], [4, 5, 6])


def test_classification_metrics():
    # TP=2, FP=1, FN=1, TN=2
    y_true = [1, 1, 1, 0, 0, 0]
    y_pred = [1, 1, 0, 1, 0, 0]

    assert accuracy_score(y_true, y_pred) == pytest.approx(4 / 6)
    assert precision_score(y_true, y_pred) == pytest.approx(2 / 3)
    assert recall_score(y_true, y_pred) == pytest.approx(2 / 3)
    assert f1_score(y_true, y_pred) == pytest.approx(2 / 3)


def test_classification_zero_division():
    y_true = [1, 1, 0, 0]
    y_pred = [0, 0, 0, 0]

    assert precision_score(y_true, y_pred) == 0.0
    assert f1_score(y_true, y_pred) == 0.0
    assert precision_score(y_true, y_pred, zero_division=1.0) == 1.0


def test_log_loss():
    y_true = [1, 0]
    y_prob = [0.9, 0.1]

    expected = -math.log(0.9)
    assert log_loss(y_true, y_prob) == pytest.approx(expected)


def test_log_loss_invalid_probability():
    with pytest.raises(ValueError, match="between 0 and 1"):
        log_loss([1, 0], [1.2, 0.1])


def test_metrics_validation_errors():
    with pytest.raises(ValueError):
        mean_squared_error([], [])

    with pytest.raises(ValueError):
        mean_squared_error([1, 2], [1])

    with pytest.raises(ValueError):
        mean_absolute_error([1, float("nan")], [1, 2])

    with pytest.raises(TypeError):
        accuracy_score([1, True], [1, 0])

    with pytest.raises(ValueError, match="binary"):
        f1_score([0, 2], [0, 1])