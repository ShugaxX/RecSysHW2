import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize

from .text import dense_cosines, sparse_cosines


PAIR_FEATURES = [
    "co_log", "co_cos", "p_candidate_given_anchor", "als_cos", "title_cos",
    "anchor_pop_log", "candidate_pop_log", "from_co", "from_als", "from_title",
]


def cooccurrence_neighbors(cooccurrence, counts, neighbors, shrinkage):
    keys = []
    n_items = len(counts)
    for anchor in range(n_items):
        start, end = cooccurrence.indptr[anchor:anchor + 2]
        items = cooccurrence.indices[start:end]
        common = cooccurrence.data[start:end]
        # Нормируем размер пересечения на размеры аудиторий и ослабляем редкие совпадения
        cosine = common / np.sqrt(counts[anchor] * counts[items])
        scores = cosine * common / (common + shrinkage)
        best = np.lexsort((items, -scores))[:neighbors]
        keys.append(np.int64(anchor) * n_items + items[best])
    return np.concatenate(keys)


def dense_neighbors(vectors, neighbors, block_size=128):
    n_items = len(vectors)
    k = min(neighbors, n_items - 1)
    keys = []
    for start in range(0, n_items, block_size):
        end = min(start + block_size, n_items)
        current = np.arange(start, end)
        # У нормированных векторов скалярное произведение равно косинусу
        # Смотрим все статьи для каждой опоры блока, саму опору исключаем
        scores = vectors[current] @ vectors.T
        scores[np.arange(len(current)), current] = -np.inf

        # Из матрицы оценок блока сохраняем только k индексов на опору
        top = np.argpartition(-scores, k - 1, axis=1)[:, :k]
        keys.append((current[:, None].astype(np.int64) * n_items + top).ravel())
    return np.concatenate(keys)


def make_pair_table(positive_history, als_items, title_sparse, title_dense,
                    k_co=50, k_als=100, k_title=40, shrinkage=10):
    counts = np.asarray(positive_history.sum(axis=0)).ravel()
    n_items = len(counts)
    # В позиции (a, i) считаем пользователей, лайкнувших обе статьи
    cooccurrence = (positive_history.T @ positive_history).tocsr()
    cooccurrence.setdiag(0)
    cooccurrence.eliminate_zeros()

    als_unit = normalize(als_items)
    sources = [
        cooccurrence_neighbors(cooccurrence, counts, k_co, shrinkage),
        dense_neighbors(als_unit, k_als),
        dense_neighbors(title_dense, k_title),
    ]

    # Код anchor * n_items + item сохраняет направление пары
    # Биты 1, 2 и 4 позволяют объединить флаги источников через побитовое ИЛИ
    packed = np.concatenate(sources)
    flags = np.repeat(np.array([1, 2, 4], dtype=np.uint8), [len(x) for x in sources])
    keys, inverse = np.unique(packed, return_inverse=True)
    mask = np.zeros(len(keys), dtype=np.uint8)
    np.bitwise_or.at(mask, inverse, flags)

    anchor = (keys // n_items).astype(np.int32)
    item = (keys % n_items).astype(np.int32)
    common = np.asarray(cooccurrence[anchor, item]).ravel()
    # Для каждой выбранной пары считаем признаки всех источников
    co_cosine = common / np.sqrt(counts[anchor] * counts[item])
    pairs = pd.DataFrame({
        "anchor": anchor, "item": item, "common_likes": common.astype(np.int32),
        "co_log": np.log1p(common),
        "co_cos": co_cosine * common / (common + shrinkage),
        "p_candidate_given_anchor": common / counts[anchor],
        "als_cos": dense_cosines(als_unit, anchor, item),
        "title_cos": sparse_cosines(title_sparse, anchor, item),
        "anchor_pop_log": np.log1p(counts[anchor]),
        "candidate_pop_log": np.log1p(counts[item]),
        "from_co": (mask & 1) != 0,
        "from_als": (mask & 2) != 0,
        "from_title": (mask & 4) != 0,
    })
    return pairs


def index_lists(pairs, keep, n_items):
    """Вернуть номера строк pairs отдельно для каждого опорного объекта."""
    rows = np.flatnonzero(keep)
    anchors = pairs["anchor"].to_numpy()[rows]
    # Пары уже упорядочены по опоре. Находим границы её строк в таблице
    boundaries = np.searchsorted(anchors, np.arange(1, n_items))
    return np.split(rows, boundaries)


def merge_candidates(anchors, seen, lists, candidate_items, relevance, limit):
    if len(anchors) == 0:
        return np.empty(0, dtype=np.int64)

    # Собираем соседей всех понравившихся статей и убираем уже оценённые
    rows = np.concatenate([lists[int(anchor)] for anchor in anchors])
    rows = rows[~np.isin(candidate_items[rows], seen)]

    order = np.lexsort((rows, candidate_items[rows], -relevance[rows]))
    rows = rows[order]

    # Первое вхождение кандидата даёт опору с максимальной релевантностью
    _, first = np.unique(candidate_items[rows], return_index=True)
    return rows[np.sort(first)[:limit]]


def row_items(matrix, row):
    start, end = matrix.indptr[row:row + 2]
    return matrix.indices[start:end]


def user_candidate_rows(users, positive_history, seen, lists, pairs, relevance, limit):
    items = pairs["item"].to_numpy()
    return {
        user: merge_candidates(
            row_items(positive_history, user), row_items(seen, user), lists, items, relevance, limit
        )
        for user in users
    }
