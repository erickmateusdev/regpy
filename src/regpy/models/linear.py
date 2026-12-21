import math
from regpy.base import BaseModel


class LinearRegression(BaseModel):
    def __init__(self, fit_intercept=True):
        super().__init__()
        if not isinstance(fit_intercept, bool):
            raise TypeError("fit_intercept must be a boolean.")
        self.fit_intercept = fit_intercept
        self.coefficients = []
        self.intercept = 0.0

    def _reset_state(self):
        super()._reset_state()
        self.coefficients = []
        self.intercept = 0.0

    def fit(self, X, y):
        self._reset_state()

        X_matrix = self._validate_matrix(X, "X")
        y_vector = self._validate_target(y, len(X_matrix))

        self.n_features = len(X_matrix[0])
        n_samples = len(X_matrix)

        if self.fit_intercept:
            design = [[1.0, *row] for row in X_matrix]
            n_parameters = self.n_features + 1
        else:
            design = X_matrix
            n_parameters = self.n_features

        if n_samples < n_parameters:
            raise ValueError(
                "Could not fit the model: redundant variables or insufficient samples."
            )

        matrix = [
            [
                sum(row[i] * row[j] for row in design)
                for j in range(n_parameters)
            ]
            for i in range(n_parameters)
        ]
        target = [
            sum(design[row][i] * y_vector[row] for row in range(n_samples))
            for i in range(n_parameters)
        ]

        if not all(math.isfinite(val) for row in matrix for val in row) or not all(
            math.isfinite(val) for val in target
        ):
            raise ValueError("Model calculations must produce finite values.")

        parameters = self._solve(matrix, target)
        if not all(math.isfinite(val) for val in parameters):
            raise ValueError("Model parameters must be finite.")

        if self.fit_intercept:
            self.intercept = parameters[0]
            self.coefficients = parameters[1:]
        else:
            self.intercept = 0.0
            self.coefficients = parameters

        self._fitted = True
        return self

    def predict(self, X):
        self._check_is_fitted()
        X_matrix = self._validate_matrix(X, "X", self.n_features)

        return [
            self.intercept + sum(coef * val for coef, val in zip(self.coefficients, row))
            for row in X_matrix
        ]

    def score(self, X, y):
        """Calculate the coefficient of determination R²."""
        predictions = self.predict(X)
        y_vector = self._validate_target(y, len(predictions))

        y_mean = sum(y_vector) / len(y_vector)
        ss_res = sum((obs - pred) ** 2 for obs, pred in zip(y_vector, predictions))
        ss_tot = sum((obs - y_mean) ** 2 for obs in y_vector)

        if ss_tot == 0.0:
            raise ValueError("R² score is undefined when y is constant.")

        return 1.0 - (ss_res / ss_tot)

    @staticmethod
    def _solve(matrix, target, tol=1e-12):
        size = len(target)
        augmented = [matrix[i][:] + [target[i]] for i in range(size)]

        for column in range(size):
            pivot = max(range(column, size), key=lambda row: abs(augmented[row][column]))
            if abs(augmented[pivot][column]) <= tol:
                raise ValueError(
                    "Could not fit the model: redundant variables or insufficient samples."
                )

            augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
            pivot_value = augmented[column][column]
            augmented[column] = [value / pivot_value for value in augmented[column]]

            for row in range(size):
                if row == column:
                    continue
                factor = augmented[row][column]
                augmented[row] = [
                    augmented[row][i] - factor * augmented[column][i]
                    for i in range(size + 1)
                ]

        return [augmented[i][-1] for i in range(size)]


Linear_regression = LinearRegression