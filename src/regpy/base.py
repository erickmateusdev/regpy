from abc import ABC, abstractmethod
import math
from numbers import Real


class BaseModel(ABC):
    """Base class for regression models."""

    def __init__(self):
        self.n_features = 0
        self._fitted = False

    @abstractmethod
    def fit(self, X, y):
        """Fit the model to the provided data."""

    @abstractmethod
    def predict(self, X):
        """Generate predictions for new samples."""

    @abstractmethod
    def score(self, X, y):
        """Calculate the model performance metric."""

    def _reset_state(self):
        """Reset the internal state before fitting again."""
        self._fitted = False
        self.n_features = 0

    def _check_is_fitted(self):
        """Ensure that the model has already been fitted."""
        if not self._fitted:
            raise ValueError("The model needs to be fitted with fit() before predict().")

    @staticmethod
    def _validate_number(value, name):
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"All values of {name} must be numeric.")
        try:
            number = float(value)
        except OverflowError as error:
            raise ValueError(f"Values of {name} must be finite.") from error
        if not math.isfinite(number):
            raise ValueError(f"Values of {name} must be finite.")
        return number

    @classmethod
    def _validate_target(cls, y, expected_samples):
        try:
            y_list = list(y)
        except TypeError as error:
            raise TypeError("y must be an iterable of numeric values.") from error

        if len(y_list) == 0:
            raise ValueError("y must contain at least one value.")
        if len(y_list) != expected_samples:
            raise ValueError("X and y must contain the same number of samples.")

        return [cls._validate_number(value, "y") for value in y_list]

    @classmethod
    def _validate_matrix(cls, values, name, expected_features=None):
        try:
            rows = list(values)
        except TypeError as error:
            raise TypeError(f"{name} must be an iterable of samples.") from error

        if len(rows) == 0:
            raise ValueError(f"{name} must contain at least one sample.")

        matrix = []
        for row in rows:
            if isinstance(row, (str, bytes)):
                raise TypeError(f"Each sample of {name} must be a list of values.")
            try:
                row_list = list(row)
            except TypeError as error:
                raise TypeError(f"Each sample of {name} must be a list of values.") from error

            feature_count = len(row_list)
            if feature_count == 0:
                raise ValueError(f"Each sample of {name} must contain at least one feature.")
            if expected_features is not None and feature_count != expected_features:
                raise ValueError(
                    f"Each sample of {name} must have {expected_features} features."
                )

            matrix.append([cls._validate_number(value, name) for value in row_list])

        if expected_features is None and any(len(row) != len(matrix[0]) for row in matrix):
            raise ValueError(f"All samples of {name} must have the same number of features.")
        return matrix