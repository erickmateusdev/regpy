import math
from regpy.base import BaseModel


def _validate_pair(y_true, y_pred):
    """Valida e converte y_true e y_pred em listas de floats finitos do mesmo tamanho."""
    try:
        true_list = list(y_true)
    except TypeError as error:
        raise TypeError("y_true must be an iterable of numeric values.") from error

    if len(true_list) == 0:
        raise ValueError("y_true must contain at least one value.")

    validated_true = [BaseModel._validate_number(v, "y_true") for v in true_list]
    validated_pred = BaseModel._validate_target(y_pred, len(validated_true))
    return validated_true, validated_pred


def _validate_binary_pair(y_true, y_pred):
    """Valida pares binários (0 ou 1) para métricas de classificação."""
    true_vals, pred_vals = _validate_pair(y_true, y_pred)

    binary_true = []
    for val in true_vals:
        if val not in (0.0, 1.0):
            raise ValueError("y_true must contain only binary values (0 or 1).")
        binary_true.append(int(val))

    binary_pred = []
    for val in pred_vals:
        if val not in (0.0, 1.0):
            raise ValueError("y_pred must contain only binary values (0 or 1).")
        binary_pred.append(int(val))

    return binary_true, binary_pred


# ==========================================
# Regression metrics
# ==========================================


def mean_squared_error(y_true, y_pred):
    """Calculate the Mean Squared Error (MSE)."""
    true_vals, pred_vals = _validate_pair(y_true, y_pred)
    n = len(true_vals)
    return sum((t - p) ** 2 for t, p in zip(true_vals, pred_vals)) / n


def root_mean_squared_error(y_true, y_pred):
    """Calculate the Root Mean Squared Error (RMSE)."""
    return math.sqrt(mean_squared_error(y_true, y_pred))


def mean_absolute_error(y_true, y_pred):
    """Calculate the Mean Absolute Error (MAE)."""
    true_vals, pred_vals = _validate_pair(y_true, y_pred)
    n = len(true_vals)
    return sum(abs(t - p) for t, p in zip(true_vals, pred_vals)) / n


def r2_score(y_true, y_pred):
    """Calculate the coefficient of determination R²."""
    true_vals, pred_vals = _validate_pair(y_true, y_pred)
    y_mean = sum(true_vals) / len(true_vals)

    ss_res = sum((t - p) ** 2 for t, p in zip(true_vals, pred_vals))
    ss_tot = sum((t - y_mean) ** 2 for t in true_vals)

    if ss_tot == 0.0:
        raise ValueError("R² score is undefined when y_true is constant.")

    return 1.0 - (ss_res / ss_tot)


# ==========================================
# Binary classification metrics
# ==========================================


def accuracy_score(y_true, y_pred):
    """Calculate the proportion of correct predictions."""
    true_vals, pred_vals = _validate_binary_pair(y_true, y_pred)
    correct = sum(1 for t, p in zip(true_vals, pred_vals) if t == p)
    return correct / len(true_vals)


def precision_score(y_true, y_pred, zero_division=0.0):
    """Calculate precision: TP / (TP + FP)."""
    true_vals, pred_vals = _validate_binary_pair(y_true, y_pred)
    tp = sum(1 for t, p in zip(true_vals, pred_vals) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(true_vals, pred_vals) if t == 0 and p == 1)

    if tp + fp == 0:
        return float(zero_division)
    return tp / (tp + fp)


def recall_score(y_true, y_pred, zero_division=0.0):
    """Calculate recall (sensitivity): TP / (TP + FN)."""
    true_vals, pred_vals = _validate_binary_pair(y_true, y_pred)
    tp = sum(1 for t, p in zip(true_vals, pred_vals) if t == 1 and p == 1)
    fn = sum(1 for t, p in zip(true_vals, pred_vals) if t == 1 and p == 0)

    if tp + fn == 0:
        return float(zero_division)
    return tp / (tp + fn)


def f1_score(y_true, y_pred, zero_division=0.0):
    """Calculate the harmonic mean of precision and recall."""
    prec = precision_score(y_true, y_pred, zero_division=zero_division)
    rec = recall_score(y_true, y_pred, zero_division=zero_division)

    if prec + rec == 0.0:
        return float(zero_division)
    return 2.0 * (prec * rec) / (prec + rec)


def log_loss(y_true, y_prob, eps=1e-15):
    """Calculate binary cross-entropy log loss from probabilities."""
    true_vals, prob_vals = _validate_pair(y_true, y_prob)

    binary_true = []
    for val in true_vals:
        if val not in (0.0, 1.0):
            raise ValueError("y_true must contain only binary values (0 or 1).")
        binary_true.append(int(val))

    total_loss = 0.0
    for t, p in zip(binary_true, prob_vals):
        if not (0.0 <= p <= 1.0):
            raise ValueError("Predicted probabilities must be between 0 and 1.")
        p_clipped = min(max(p, eps), 1.0 - eps)
        total_loss += -(t * math.log(p_clipped) + (1 - t) * math.log(1.0 - p_clipped))

    return total_loss / len(binary_true)