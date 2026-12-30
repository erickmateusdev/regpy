import math
from regpy.base import BaseModel


class LogisticRegression(BaseModel):
    def __init__(
        self,
        learning_rate=0.1,
        max_iter=1000,
        tol=1e-6,
        fit_intercept=True,
    ):
        super().__init__()
        if not isinstance(fit_intercept, bool):
            raise TypeError("fit_intercept must be a boolean.")
        if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter <= 0:
            raise ValueError("max_iter must be a positive integer.")

        lr = self._validate_number(learning_rate, "learning_rate")
        if lr <= 0:
            raise ValueError("learning_rate must be greater than 0.")

        tolerance = self._validate_number(tol, "tol")
        if tolerance < 0:
            raise ValueError("tol must be non-negative.")

        self.learning_rate = lr
        self.max_iter = max_iter
        self.tol = tolerance
        self.fit_intercept = fit_intercept
        self.coefficients = []
        self.intercept = 0.0
        self.n_iter_ = 0

    def _reset_state(self):
        super()._reset_state()
        self.coefficients = []
        self.intercept = 0.0
        self.n_iter_ = 0

    @staticmethod
    def _sigmoid(z):
        if z >= 0:
            return 1.0 / (1.0 + math.exp(-z))
        exp_z = math.exp(z)
        return exp_z / (1.0 + exp_z)

    @classmethod
    def _validate_binary_target(cls, y, expected_samples):
        y_vector = cls._validate_target(y, expected_samples)
        binary_y = []
        for value in y_vector:
            if value == 0.0:
                binary_y.append(0)
            elif value == 1.0:
                binary_y.append(1)
            else:
                raise ValueError("y must contain only binary values (0 or 1).")

        if len(set(binary_y)) < 2:
            raise ValueError("y must contain at least two classes (0 and 1).")

        return binary_y

    def fit(self, X, y):
        self._reset_state()

        X_matrix = self._validate_matrix(X, "X")
        y_vector = self._validate_binary_target(y, len(X_matrix))

        self.n_features = len(X_matrix[0])
        n_samples = len(X_matrix)

        weights = [0.0] * self.n_features
        bias = 0.0

        columns = list(zip(*X_matrix))

        if self.fit_intercept:
            means = [math.fsum(column) / n_samples for column in columns]
        else:
            means = [0.0] * self.n_features

        stds = []
        for column, mean in zip(columns, means):
            std = math.hypot(*(x - mean for x in column)) / math.sqrt(n_samples)
            # Constant columns carry no information to rescale.
            if self.fit_intercept and min(column) == max(column):
                std = 0.0
            stds.append(std if std > 0 else 1.0)

        Z = [
            [(x - m) / s for x, m, s in zip(row, means, stds)]
            for row in X_matrix
        ]

        for iteration in range(1, self.max_iter + 1):
            grad_w = [0.0] * self.n_features
            grad_b = 0.0

            for row, target in zip(Z, y_vector):
                linear_output = bias + sum(w * x for w, x in zip(weights, row))
                if not math.isfinite(linear_output):
                    raise ValueError("Model calculations must produce finite values.")

                prediction = self._sigmoid(linear_output)
                error = prediction - target

                grad_b += error
                for j in range(self.n_features):
                    grad_w[j] += error * row[j]

            grad_b /= n_samples
            grad_w = [g / n_samples for g in grad_w]

            max_update = 0.0
            if self.fit_intercept:
                step_b = self.learning_rate * grad_b
                bias -= step_b
                max_update = max(max_update, abs(step_b))

            for j in range(self.n_features):
                step_w = self.learning_rate * grad_w[j]
                weights[j] -= step_w
                max_update = max(max_update, abs(step_w))

            if not math.isfinite(bias) or not all(math.isfinite(w) for w in weights):
                raise ValueError("Model parameters must be finite.")

            self.n_iter_ = iteration
            if max_update <= self.tol:
                break

        # Convert the weights back to the original scale of X.
        self.coefficients = [w / s for w, s in zip(weights, stds)]
        self.intercept = bias - sum(c * m for c, m in zip(self.coefficients, means))
        self._fitted = True
        return self

    def predict_proba(self, X):
        """Retorna a probabilidade estimada da classe positiva (y = 1) para cada amostra."""
        self._check_is_fitted()
        X_matrix = self._validate_matrix(X, "X", self.n_features)

        probabilities = []
        for row in X_matrix:
            z = self.intercept + sum(w * x for w, x in zip(self.coefficients, row))
            probabilities.append(self._sigmoid(z))
        return probabilities

    def predict(self, X, threshold=0.5):
        """Return predicted classes (0 or 1) based on the threshold."""
        thresh = self._validate_number(threshold, "threshold")
        if not (0.0 < thresh < 1.0):
            raise ValueError("threshold must be between 0 and 1 (exclusive).")

        probabilities = self.predict_proba(X)
        return [1 if prob >= thresh else 0 for prob in probabilities]

    def score(self, X, y):
        """Calculate mean accuracy over the provided samples."""
        predictions = self.predict(X)
        y_vector = self._validate_target(y, len(predictions))

        binary_y = []
        for value in y_vector:
            if value not in (0.0, 1.0):
                raise ValueError("y must contain only binary values (0 or 1).")
            binary_y.append(int(value))

        correct = sum(1 for pred, obs in zip(predictions, binary_y) if pred == obs)
        return correct / len(binary_y)