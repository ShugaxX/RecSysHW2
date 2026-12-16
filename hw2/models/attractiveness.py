import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from .i2i import PAIR_FEATURES, row_items


def rated_triples(ratings, positives, lists, pairs):
    """Собрать тройки по известным оценкам кандидатов из A или V."""
    items = pairs["item"].to_numpy()
    # -1 обозначает отсутствие оценки, наблюдаемый 0 оставляем как отрицательный пример
    available_rating = np.full(positives.shape[1], -1, dtype=np.int8)
    anchors = pairs["anchor"].to_numpy()
    parts = []

    for user, group in ratings.groupby("user", sort=False):
        user_anchors = row_items(positives, user)
        if len(user_anchors) == 0:
            continue

        rated_items = group["item"].to_numpy()
        available_rating[rated_items] = group["rating"].to_numpy()
        # Здесь сохраняем разные опоры одного кандидата, чтобы сравнить порядок внутри каждой
        rows = np.concatenate([lists[anchor] for anchor in user_anchors])
        labels = available_rating[items[rows]]

        observed = labels >= 0
        if observed.any():
            parts.append(pd.DataFrame({
                "user": np.int32(user), "anchor": anchors[rows[observed]],
                "item": items[rows[observed]], "pair_row": rows[observed],
                "rating": labels[observed],
            }))
        # Очищаем оценки перед переходом к следующему пользователю
        available_rating[rated_items] = -1
    return pd.concat(parts, ignore_index=True)


def history_statistics(positives, seen):
    likes = np.asarray(positives.sum(axis=0)).ravel()
    reviews = np.asarray(seen.sum(axis=0)).ravel()
    # Сглаживаем долю лайков статьи десятью условными оценками со средней долей лайков по H
    prior = likes.sum() / reviews.sum()
    return {
        "item_rate": (likes + 10 * prior) / (reviews + 10),
        "history_likes": np.diff(positives.indptr),
        "history_ratings": np.diff(seen.indptr),
    }


def ranker_features(pairs, relevance, users, rows, als, statistics):
    # Сохраняем признаки пары и добавляем прогноз ALS для конкретного пользователя
    features = pairs.iloc[rows][PAIR_FEATURES].reset_index(drop=True).copy()
    items = pairs["item"].to_numpy()[rows]
    features["relevance"] = relevance[rows]
    features["als_user_item"] = np.einsum("ij,ij->i", als.user_factors[users], als.item_factors[items])
    features["history_likes_log"] = np.log1p(statistics["history_likes"][users])
    features["history_like_rate"] = (
        statistics["history_likes"][users] / statistics["history_ratings"][users]
    )
    features["candidate_like_rate"] = statistics["item_rate"][items]
    return features


def fit_attractiveness(x, triples, max_leaf_nodes, max_iter, seed=42):
    # Делим вес одного отклика между всеми опорами, которые привели к статье
    repeats = triples.groupby(["user", "item"])["item"].transform("size").to_numpy()
    weights = 1.0 / repeats
    weights /= weights.mean()

    classifier = HistGradientBoostingClassifier(
        max_leaf_nodes=max_leaf_nodes, max_iter=max_iter, min_samples_leaf=30,
        learning_rate=0.08, l2_regularization=1.0, early_stopping=False, random_state=seed,
    )
    return classifier.fit(x, triples["rating"], sample_weight=weights)


def predict_attractiveness(users, candidate_rows, pairs, relevance, als, statistics, classifier, batch_size=128):
    items = pairs["item"].to_numpy()
    top = {}
    # Пакетное предсказание ограничивает размер таблицы признаков в памяти
    for start in range(0, len(users), batch_size):
        batch = users[start:start + batch_size]
        rows = [candidate_rows[user] for user in batch]
        pairs_in_batch = np.concatenate(rows)
        if len(pairs_in_batch):
            features = ranker_features(
                pairs, relevance, np.repeat(batch, [len(row) for row in rows]),
                pairs_in_batch, als, statistics,
            )
            scores = classifier.predict_proba(features)[:, 1]
        else:
            scores = np.empty(0)
        # Возвращаем предсказания к спискам пользователей и сортируем каждый отдельно
        end = 0
        for user, row in zip(batch, rows):
            start_score, end = end, end + len(row)
            order = np.lexsort((items[row], -scores[start_score:end]))[:10]
            top[user] = items[row[order]]
    return top
