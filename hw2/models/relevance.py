import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .i2i import PAIR_FEATURES
from .text import dense_cosines, sparse_cosines


def label_pairs(pairs, lexical, semantic, n_items, seed=42):
    anchor = pairs["anchor"].to_numpy()
    item = pairs["item"].to_numpy()

    # Пары (a, i) и (i, a) получают одинаковый ключ и попадают в одну выборку
    groups = np.minimum(anchor, item).astype(np.int64) * n_items + np.maximum(anchor, item)
    build, validation = next(
        GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed).split(pairs, groups=groups)
    )

    lexical_scores = sparse_cosines(lexical, anchor, item)
    semantic_scores = dense_cosines(semantic, anchor, item)

    # Пороги автоматической разметки считаем только по обучающим парам
    lexical_cut = max(0.05, float(np.quantile(lexical_scores[build], 0.60)))
    semantic_cut = float(np.quantile(semantic_scores[build], 0.70))
    labels = ((lexical_scores >= lexical_cut) & (semantic_scores >= semantic_cut)).astype(np.int8)
    return labels, build, validation, (lexical_cut, semantic_cut), lexical_scores, semantic_scores


def fit_relevance(pairs, labels, build):
    # Косинусы по текстам задают метку. Модель учится по признакам из таблицы пар
    classifier = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=500))
    classifier.fit(pairs.iloc[build][PAIR_FEATURES], labels[build])
    # Получаем единый список оценок для валидации и фильтрации соседей каждой опоры
    scores = classifier.predict_proba(pairs[PAIR_FEATURES])[:, 1]
    return classifier, scores
