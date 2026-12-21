# regpy

A lightweight, pure-Python library for statistical regression and binary classification.

`regpy` implements the mathematical foundations directly using only the Python standard library. It does not depend on NumPy or SciPy and includes ordinary least squares, logistic regression, input validation, and model evaluation utilities.

> **Status:** active development

## Features

- Zero third-party runtime dependencies
- Linear regression with or without an intercept
- Binary logistic regression with configurable gradient descent
- Shared `BaseModel` validation and fitted-state helpers
- Regression and binary classification metrics
- Support for iterables as input
- Automated tests with `pytest`

## Installation

### From GitHub

```bash
pip install git+https://github.com/erickmateusdev/regpy.git
```

### Local development

```bash
git clone https://github.com/erickmateusdev/regpy.git
cd regpy
pip install -e .
pip install pytest
```

## Linear Regression

For a design matrix \(X\), linear regression estimates:

\[
\hat{y} = \beta_0 + X\beta
\]

The implementation solves the normal equations:

\[
(X^TX)\beta = X^Ty
\]

using Gauss-Jordan elimination with partial pivoting.

```python
from regpy.models.linear import LinearRegression

X = [
    [1.0, 1.0],
    [2.0, 1.0],
    [1.0, 2.0],
    [3.0, 2.0],
    [4.0, 3.0],
]
y = [10.0, 12.0, 13.0, 17.0, 22.0]

model = LinearRegression()
model.fit(X, y)

print(model.intercept)
print(model.coefficients)
print(model.predict([[6.0, 1.0], [10.0, 3.0]]))
print(model.score(X, y))
```

Set `fit_intercept=False` to fit a model without a constant term.

```python
model = LinearRegression(fit_intercept=False)
model.fit([[1], [2], [3]], [3, 6, 9])
```

## Logistic Regression

The logistic model estimates the probability of the positive class:

\[
P(y=1\mid x)=\sigma(z),
\qquad
\sigma(z)=\frac{1}{1+e^{-z}},
\qquad
z=\beta_0+x^T\beta
\]

It minimizes binary cross-entropy with batch gradient descent.

```python
from regpy.models.logistic import LogisticRegression

X = [[1.0], [2.0], [3.0], [6.0], [7.0], [8.0]]
y = [0, 0, 0, 1, 1, 1]

model = LogisticRegression(
    learning_rate=0.5,
    max_iter=2000,
)
model.fit(X, y)

probabilities = model.predict_proba([[2.5], [6.5]])
classes = model.predict([[2.5], [6.5]], threshold=0.5)

print(probabilities)
print(classes)
print(model.score(X, y))
```

## Evaluation Metrics

### Regression

Mean Squared Error:

\[
\operatorname{MSE}(y,\hat y)=\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat y_i)^2
\]

Coefficient of determination:

\[
R^2=1-\frac{\sum_i(y_i-\hat y_i)^2}
{\sum_i(y_i-\bar y)^2}
\]

```python
from regpy.metrics import (
    mean_squared_error,
    root_mean_squared_error,
    mean_absolute_error,
    r2_score,
)

y_true = [3.0, 5.0, 7.0]
y_pred = [2.8, 5.2, 6.9]

print(mean_squared_error(y_true, y_pred))
print(root_mean_squared_error(y_true, y_pred))
print(mean_absolute_error(y_true, y_pred))
print(r2_score(y_true, y_pred))
```

### Binary Classification

Let \(TP\), \(FP\), and \(FN\) denote true positives, false positives, and false negatives.

\[
\text{Accuracy}=\frac{TP+TN}{TP+TN+FP+FN}
\]

\[
\text{Precision}=\frac{TP}{TP+FP},
\qquad
\text{Recall}=\frac{TP}{TP+FN}
\]

\[
F_1=2\frac{\text{Precision}\cdot\text{Recall}}
{\text{Precision}+\text{Recall}}
\]

```python
from regpy.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    log_loss,
)

y_true = [0, 1, 1, 0]
y_pred = [0, 1, 0, 0]

print(accuracy_score(y_true, y_pred))
print(precision_score(y_true, y_pred))
print(recall_score(y_true, y_pred))
print(f1_score(y_true, y_pred))
print(log_loss(y_true, [0.1, 0.8, 0.3, 0.2]))
```

## Input Validation

Both models accept:

- Lists, tuples, generators, and other iterables
- Numeric `Real` values
- Matrices with a consistent number of features

The library rejects:

- Booleans used as numeric values
- `NaN` and infinite values
- Empty or ragged matrices
- Mismatched target lengths
- Incompatible prediction dimensions
- Singular or insufficient linear systems

## Project Structure

```text
regpy/
├── pyproject.toml
├── README.md
├── src/
│   └── regpy/
│       ├── __init__.py
│       ├── base.py
│       ├── metrics.py
│       └── models/
│           ├── __init__.py
│           ├── linear.py
│           └── logistic.py
└── tests/
    ├── test_linear.py
    ├── test_logistic.py
    └── test_metrics.py
```

## Running the Tests

```bash
python -m pytest
```

For verbose output:

```bash
python -m pytest -v
```

## License

This project is available under the MIT License.
