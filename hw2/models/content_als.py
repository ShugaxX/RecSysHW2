import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve


class ContentALS:
    """iALS, в котором регуляризация приближает векторы статей к проекции заголовков."""

    def __init__(self, factors=32, alpha=20.0, reg_user=10.0, reg_item=15.0,
                 reg_projection=1.0, iterations=10, seed=42):
        self.factors = factors
        self.alpha = alpha
        self.reg_user = reg_user
        self.reg_item = reg_item
        self.reg_projection = reg_projection
        self.iterations = iterations
        self.seed = seed

    def _solve_rows(self, positive, fixed, regularization, prior=None):
        dim = fixed.shape[1]

        # Вклад с весом 1 от всех строк fixed одинаков для любого пользователя или статьи
        base = fixed.T @ fixed + regularization * np.eye(dim, dtype=fixed.dtype)
        factors = np.empty((positive.shape[0], dim), dtype=fixed.dtype)

        for row in range(len(factors)):
            start, end = positive.indptr[row:row + 2]
            selected = fixed[positive.indices[start:end]]

            # Добавляем alpha к весу лайков. Только у них целевое значение равно 1
            lhs = base + self.alpha * (selected.T @ selected)
            rhs = (1 + self.alpha) * selected.sum(axis=0)
            # Для статьи центр регуляризации равен проекции заголовка
            if prior is not None:
                rhs += regularization * prior[row]

            factors[row] = solve(lhs, rhs, assume_a="pos", check_finite=False)
        return factors

    def fit(self, positive, content):
        content = np.asarray(content, dtype=np.float32)
        rng = np.random.default_rng(self.seed)
        item_factors = rng.normal(0.0, 0.01, (positive.shape[1], self.factors)).astype(np.float32)
        positive_by_item = positive.T.tocsr()

        # Левая часть системы для W зависит только от признаков E и регуляризации
        identity = np.eye(content.shape[1], dtype=content.dtype)
        projection_system = cho_factor(
            content.T @ content + (self.reg_projection / self.reg_item) * identity,
            check_finite=False,
        )
        projection = np.zeros((content.shape[1], self.factors), dtype=content.dtype)

        # По очереди обновляем векторы пользователей, статей и проекцию заголовков
        for _ in range(self.iterations):
            user_factors = self._solve_rows(positive, item_factors, self.reg_user)
            item_factors = self._solve_rows(
                positive_by_item, user_factors, self.reg_item, prior=content @ projection
            )
            projection = cho_solve(projection_system, content.T @ item_factors, check_finite=False)

        # Пересчитываем пользователей с итоговыми векторами статей для персональных прогнозов
        self.user_factors = self._solve_rows(positive, item_factors, self.reg_user)
        self.item_factors = item_factors
        self.projection = projection
        return self
