import numpy as np
import pandas as pd

from models.i2i import row_items


def make_truth(future, users, items, seen, positives):
    # Цели берём из V или теста. Опоры берём только из лайков H
    # seen задаёт уже оценённые статьи, которые нельзя рекомендовать
    positives_future = future.loc[future["rating"] == 1, ["user_id", "item_id"]].copy()

    # Переводим ID в индексы матрицы. Отсутствующий пользователь или статья дают -1
    user_index = users.get_indexer(positives_future["user_id"])
    item_index = items.get_indexer(positives_future["item_id"])

    # В CSR разность соседних элементов indptr равна числу записей в строке
    # has_history[u] равно True, если у пользователя u есть хотя бы один лайк в истории
    has_history = np.diff(positives.indptr) > 0

    # Указываем только первую причину исключения каждого тестового или валидационного лайка
    reasons = np.full(len(positives_future), "В оценке", dtype=object)

    known_user = user_index >= 0
    reasons[~known_user] = "Пользователь вне подвыборки"

    reasons[known_user & ~has_history[user_index]] = "Нет положительной опоры"

    reasons[(reasons == "В оценке") & (item_index < 0)] = "Статья вне каталога"

    # В row сохраняем исходные позиции прошедших строк, чтобы позже обновить их статусы
    warm = pd.DataFrame({"row": np.flatnonzero(reasons == "В оценке")})
    warm["user"] = user_index[warm["row"]]
    warm["item"] = item_index[warm["row"]]

    truth = {}
    for user, group in warm.groupby("user", sort=True):
        # Для каждой отложенной статьи пользователя проверяем, оценивал ли он её раньше
        known = np.isin(group["item"], row_items(seen, user), assume_unique=True)

        reasons[group.loc[known, "row"]] = "Статья уже оценена"

        targets = set(group.loc[~known, "item"].to_numpy())
        if targets:
            truth[int(user)] = targets

    # Считаем по каждому статусу число пар "пользователь, статья" и число разных статей
    target_report = (
        positives_future.assign(status=reasons).groupby("status").agg(
            пар=("item_id", "size"), статей=("item_id", "nunique"),
        )
    )

    # Отмечаем пользователей, у которых был хотя бы один отложенный лайк до фильтрации статей
    has_future = np.zeros(len(users), dtype=bool)
    has_future[user_index[known_user]] = True

    user_report = pd.Series({
        "Выбрано пользователей": len(users),
        "Без положительной опоры": int((~has_history).sum()),
        "Есть опора, без оценки 1 в отложенной части": int((has_history & ~has_future).sum()),
        # Из числа пользователей с опорой и отложенным лайком вычитаем тех, кто вошёл в truth
        "Есть опора и оценка 1, но все цели исключены": int(
            (has_history & has_future).sum() - len(truth)
        ),
        "В метрике": len(truth),
    })

    return truth, target_report, user_report


def user_metrics(recommendations, truth, k=10):
    discounts = 1 / np.log2(np.arange(2, k + 2))
    recalls, ndcgs = [], []

    for user, targets in truth.items():
        ranked = recommendations[user][:k]
        hits = np.isin(ranked, list(targets), assume_unique=True)
        recalls.append(hits.sum() / len(targets))

        # В идеальном DCG учитываем все допустимые цели, включая пропущенные при поиске
        ndcgs.append(hits @ discounts[:len(hits)] / discounts[:min(k, len(targets))].sum())
    return {f"NDCG@{k}": float(np.mean(ndcgs)), f"Recall@{k}": float(np.mean(recalls))}


def retrieval_recall(candidate_rows, items, relevance, truth, threshold):
    values = []
    lengths = []
    # Сравниваем пороги на тех же пользователях и с тем же лимитом кандидатов
    for user, targets in truth.items():
        rows = candidate_rows[user]
        current = items[rows[relevance[rows] >= threshold]]
        values.append(np.isin(current, list(targets), assume_unique=True).sum() / len(targets))
        lengths.append(len(current))
    return float(np.mean(values)), float(np.mean(lengths))


def relevance_grid(pairs, scores, weak_labels, validation_rows, val_candidates,
                   truth_val, n_items, min_recall_fraction=0.90):
    candidate_items = pairs["item"].to_numpy()
    val_scores = scores[validation_rows]
    thresholds = np.unique(np.r_[0.0, np.quantile(val_scores, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])])
    rows = []
    for threshold in thresholds:
        keep = scores >= threshold
        val_keep = val_scores >= threshold
        recall, user_length = retrieval_recall(
            val_candidates, candidate_items, scores, truth_val, threshold
        )
        rows.append({
            "threshold": threshold, "weak_precision": weak_labels[validation_rows][val_keep].mean(),
            "retained_label_pairs": int(val_keep.sum()),
            "mean_i2i_length": keep.sum() / n_items,
            "mean_candidates": user_length, "candidate_recall": recall,
        })
    table = pd.DataFrame(rows)
    # Среди допустимых порогов повышаем долю единиц по автоматическим меткам
    candidates = table.loc[table["candidate_recall"] >= min_recall_fraction * table.iloc[0]["candidate_recall"]]
    best = candidates.sort_values(["weak_precision", "threshold"], ascending=False).iloc[0]
    return table, float(best["threshold"])


def group_ndcg(triples, scores, k=10):
    data = triples[["user", "anchor", "item", "rating"]].copy()
    data["score"] = scores
    group_columns = ["user", "anchor"]
    # В группах с одинаковыми оценками перестановка статей не меняет качества порядка
    summary = data.groupby(group_columns)["rating"].agg(["size", "sum"])
    mixed = summary.loc[(summary["sum"] > 0) & (summary["sum"] < summary["size"])]
    ranked = data.sort_values(
        ["user", "anchor", "score", "item"], ascending=[True, True, False, True]
    )
    rank = ranked.groupby(group_columns, sort=False).cumcount().to_numpy()
    top = ranked.loc[rank < k].copy()
    top["gain"] = top["rating"] / np.log2(rank[rank < k] + 2)
    dcg = top.groupby(group_columns)["gain"].sum().reindex(mixed.index)

    # Для идеального порядка берём первые позиции по числу единиц в группе
    discount_prefix = np.r_[0, (1 / np.log2(np.arange(2, k + 2))).cumsum()]
    ideal = discount_prefix[np.minimum(k, mixed["sum"].to_numpy())]
    return float(np.mean(dcg.to_numpy() / ideal)), len(mixed), len(summary)


def popularity_top(users, likes, seen, k=10):
    order = np.lexsort((np.arange(len(likes)), -likes))
    return {
        user: order[~np.isin(order, row_items(seen, user))][:k]
        for user in users
    }
