import pytest
from regpy.models.logistic import LogisticRegression


def test_simple_binary_classification():
    X = [[1], [2], [3], [7], [8], [9]]
    y = [0, 0, 0, 1, 1, 1]

    modelo = LogisticRegression(learning_rate=0.5, max_iter=2000)
    modelo.fit(X, y)

    assert modelo.predict([[1.5], [8.5]]) == [0, 1]
    assert modelo.score(X, y) == 1.0


def test_predict_proba_bounds_and_order():
    X = [[-5], [-2], [2], [5]]
    y = [0, 0, 1, 1]

    modelo = LogisticRegression(learning_rate=0.5, max_iter=1000).fit(X, y)
    probs = modelo.predict_proba([[-10], [0], [10]])

    assert all(0.0 <= p <= 1.0 for p in probs)
    assert probs[0] < 0.1
    assert probs[1] == pytest.approx(0.5, abs=1e-2)
    assert probs[2] > 0.9


def test_multiple_features_classification():
    X = [
        [1, 1],
        [1, 2],
        [2, 1],
        [6, 6],
        [7, 5],
        [5, 7],
    ]
    y = [0, 0, 0, 1, 1, 1]

    modelo = LogisticRegression(learning_rate=0.5, max_iter=2000).fit(X, y)

    assert modelo.predict([[1.5, 1.5], [6.5, 6.5]]) == [0, 1]
    assert modelo.score(X, y) == 1.0


def test_sigmoid_extreme_values_no_overflow():
    assert LogisticRegression._sigmoid(10000) == 1.0
    assert LogisticRegression._sigmoid(-10000) == 0.0
    assert LogisticRegression._sigmoid(0) == 0.5


def test_custom_threshold():
    X = [[1], [2], [8], [9]]
    y = [0, 0, 1, 1]

    modelo = LogisticRegression(learning_rate=0.5, max_iter=1000).fit(X, y)
    # No ponto médio x=5, probabilidade ~ 0.5
    assert modelo.predict([[5]], threshold=0.2) == [1]
    assert modelo.predict([[5]], threshold=0.8) == [0]


def test_invalid_threshold():
    X = [[1], [2], [8], [9]]
    y = [0, 0, 1, 1]
    modelo = LogisticRegression().fit(X, y)

    with pytest.raises(ValueError, match="between 0 and 1"):
        modelo.predict([[5]], threshold=1.0)

    with pytest.raises(ValueError, match="between 0 and 1"):
        modelo.predict([[5]], threshold=0.0)


def test_fit_without_intercept():
    X = [[-3], [-1], [1], [3]]
    y = [0, 0, 1, 1]

    modelo = LogisticRegression(fit_intercept=False, learning_rate=0.5).fit(X, y)

    assert modelo.intercept == 0.0
    assert modelo.predict([[-2], [2]]) == [0, 1]


def test_non_binary_target_raises():
    X = [[1], [2], [3]]
    y = [0, 1, 2]

    with pytest.raises(ValueError, match="binary values"):
        LogisticRegression().fit(X, y)


def test_single_class_target_raises():
    X = [[1], [2], [3]]
    y = [1, 1, 1]

    with pytest.raises(ValueError, match="at least two classes"):
        LogisticRegression().fit(X, y)


def test_early_stopping_with_tolerance():
    X = [[-2], [-1], [1], [2]]
    y = [0, 0, 1, 1]

    modelo = LogisticRegression(learning_rate=0.5, max_iter=10000, tol=1e-3).fit(X, y)
    assert modelo.n_iter_ < 10000


def test_invalid_hyperparameters():
    with pytest.raises(ValueError, match="learning_rate"):
        LogisticRegression(learning_rate=0)

    with pytest.raises(ValueError, match="max_iter"):
        LogisticRegression(max_iter=-10)

    with pytest.raises(ValueError, match="tol"):
        LogisticRegression(tol=-1e-5)

    with pytest.raises(TypeError, match="fit_intercept"):
        LogisticRegression(fit_intercept=1)


def test_predict_before_training():
    modelo = LogisticRegression()
    with pytest.raises(ValueError, match="needs to be fitted"):
        modelo.predict([[1]])
    with pytest.raises(ValueError, match="needs to be fitted"):
        modelo.predict_proba([[1]])


def test_failed_refit_invalidates_previous_model():
    modelo = LogisticRegression().fit([[1], [5]], [0, 1])

    with pytest.raises(ValueError):
        modelo.fit([[1], [5]], [0, 2])

    with pytest.raises(ValueError, match="needs to be fitted"):
        modelo.predict([[3]])

def test_fit_handles_offset_features():
    X = [[i] for i in range(1000, 1010)]
    y = [0] * 5 + [1] * 5

    model = LogisticRegression().fit(X, y)

    assert model.score(X, y) == 1.0