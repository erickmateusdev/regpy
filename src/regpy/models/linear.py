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

        if n_samples < self.n_features + int(self.fit_intercept):
            raise ValueError(
                "Could not fit the model: redundant variables or insufficient samples."
            )

        try:
            parameters = self._least_squares(X_matrix, y_vector)
        except OverflowError as error:
            raise ValueError("Model calculations must produce finite values.") from error

        self.intercept, self.coefficients = parameters

        self._fitted = True
        return self

    def _least_squares(self, X_matrix, y_vector):
        """Solve on centered, unit-norm columns, then undo both transformations."""
        n_samples = len(y_vector)
        columns = [list(column) for column in zip(*X_matrix)]

        if self.fit_intercept:
            x_means = [math.fsum(column) / n_samples for column in columns]
            y_mean = math.fsum(y_vector) / n_samples
        else:
            x_means = [0.0] * len(columns)
            y_mean = 0.0

        scaled = []
        scales = []
        for column, mean in zip(columns, x_means):
            centered = [value - mean for value in column]
            scale = math.hypot(*centered)
            # A constant column leaves only rounding noise after centering.
            if scale <= 1e-14 * math.hypot(*column):
                raise ValueError(
                    "Could not fit the model: redundant variables or insufficient samples."
                )
            scales.append(scale)
            scaled.append([value / scale for value in centered])

        centered_y = [value - y_mean for value in y_vector]
        matrix = [[math.fsum(a * b for a, b in zip(u, v)) for v in scaled] for u in scaled]
        target = [math.fsum(a * b for a, b in zip(u, centered_y)) for u in scaled]

        coefficients = [
            beta / scale for beta, scale in zip(self._solve(matrix, target), scales)
        ]
        intercept = y_mean - math.fsum(c * m for c, m in zip(coefficients, x_means))

        if not all(math.isfinite(value) for value in [intercept, *coefficients]):
            raise ValueError("Model parameters must be finite.")

        return intercept, coefficients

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