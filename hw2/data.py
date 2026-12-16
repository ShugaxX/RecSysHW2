import csv
import gzip
import heapq
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


# Чтение оценок:
# Берем не более max_users пользователей, которые в trainRatings позитивно оценили не менее 10 статей,
# и негативно оценили также не менее 10 статей
def read_ratings(path, max_users=6000, min_likes=10, min_dislikes=10, seed=42):
    """Отобрать пользователей по trainRatings, сохранив их исходный testRatings"""
    rng = np.random.default_rng(seed)
    csv.field_size_limit(2**26)
    selected = []
    users = set()
    raw_items = set()
    raw_train_items = set()
    raw_labels = Counter()
    raw_sizes = Counter()

    # Читаем сжатый файл без предварительной распаковки на диск
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        # Последовательно получаем строки CSV в виде словарей, где в качестве ключей выступают имена столбцов
        for row in csv.DictReader(stream):
            user = int(row["userId"])
            users.add(user)

            # В CSV словари записаны с одинарными кавычками вокруг целочисленных ID
            train = json.loads(row["trainRatings"].replace("'", '"'))
            test = json.loads(row["testRatings"].replace("'", '"'))

            raw_train_items.update(train.keys())
            raw_items.update(train.keys())
            raw_items.update(test.keys())

            # Подсчитаем количество нулей и единиц
            counts = Counter(train.values())
            raw_labels.update(counts)
            # Добавим размеры соответствующих словарей
            raw_sizes.update(train=len(train), test=len(test))
            
            # Исключаем пользователей, неудовлетворивших требованиям
            # Увеличим количество корректных пользователей
            if counts[1] < min_likes or counts[0] < min_dislikes:
                continue
            raw_sizes["eligible"] += 1

            # Чтобы не брать просто первые 6000 пользователей файла,
            # каждому подходящему пользователю присваивается случайное число
            # Оставляем пользователей с 6000 наименьшими случайными числами!
            entry = (-rng.random(), user, row["trainRatings"], row["testRatings"])
            if len(selected) < max_users:
                # selected - это min-heap
                heapq.heappush(selected, entry)
            elif entry > selected[0]:
                # Это и поддерживает то что выбираем с наименьшими случайными числами
                heapq.heapreplace(selected, entry)

    # Формируем итоговые таблицы
    train_rows, test_rows = [], []
    for _, user, train_text, test_text in sorted(selected, key=lambda x: x[1]):
        for entries, packed in [(train_rows, train_text), (test_rows, test_text)]:
            ratings = json.loads(packed.replace("'", '"'))
            entries.extend((user, int(item), value) for item, value in ratings.items())

    # Переводим все в удобную pandas табличку
    columns = ["user_id", "item_id", "rating"]
    train = pd.DataFrame(train_rows, columns=columns)
    test = pd.DataFrame(test_rows, columns=columns)

    summary = {
        "users": len(users), "items": len(raw_items), "train_items": len(raw_train_items),
        "train": raw_sizes["train"], "test": raw_sizes["test"],
        "eligible": raw_sizes["eligible"], "train_labels": dict(raw_labels),
    }
    return train, test, summary

# Разбиваем train часть еще на три части: на историю, аттрактивность и валидацию
def split_train(train, seed=42, history_share=0.60, fit_share=0.20):
    """Стратифицированно разбить каждую историю по наблюдаемым 0 и 1"""
    rng = np.random.default_rng(seed)
    # Сортируем строки таблицы
    ordered = train.sort_values(["user_id", "rating", "item_id"]).reset_index(drop=True)
    # Массив, в котором будет храниться принадлежность каждой строки к одной из трех выборок
    split = np.empty(len(ordered), dtype=np.int8)

    # Получаем массивы с позициями, соответствующими в отсортированном массиве пользователю с конкретным рейтингом (0 или 1)
    for indices in ordered.groupby(["user_id", "rating"], sort=False).indices.values():
        shuffled = rng.permutation(indices)

        n_history = int(len(indices) * history_share)
        n_fit = int(len(indices) * fit_share)

        split[shuffled[:n_history]] = 0
        split[shuffled[n_history:n_history + n_fit]] = 1
        split[shuffled[n_history + n_fit:]] = 2

    return tuple(ordered.loc[split == idx].copy() for idx in range(3))

# Получаем метаданные статей: идентификаторы, заголовки, полные текста
def read_metadata(path, item_ids):
    """Сохранить заголовок и начало статьи только для нужных ID"""
    needed = set(map(int, item_ids))
    rows = []
    csv.field_size_limit(2**26)

    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            item = int(row["itemId"])
            if item not in needed:
                continue

            title = " ".join(row["title"].split())
            content = " ".join(row["content"].split())

            rows.append((item, title, content))
            needed.remove(item)
            if not needed:
                break

    return pd.DataFrame(rows, columns=["item_id", "title", "content"]).set_index("item_id").sort_index()

# Переводим сырые id пользователей и статей в компактные
def encode_pairs(frame, users, items):
    users_encoded = users.get_indexer(frame["user_id"])
    items_encoded = items.get_indexer(frame["item_id"])

    present = (users_encoded >= 0) & (items_encoded >= 0)

    return pd.DataFrame({
        "user": users_encoded[present].astype(np.int32),
        "item": items_encoded[present].astype(np.int32),
        "rating": frame["rating"].to_numpy()[present].astype(np.int8),
    })


def binary_matrix(frame, shape):
    return csr_matrix(
        (np.ones(len(frame), dtype=np.float32), (frame["user"], frame["item"])),
        shape=shape,
    )


def dataset_summary(raw, train, test, history, attraction, validation, metadata, encoded_history):
    return pd.DataFrame([
        {
            "Этап": "Исходный архив", "Пользователи": raw["users"], "Объекты": raw["items"],
            "Оценки": raw["train"] + raw["test"],
        },
        {
            "Этап": "Подвыборка, trainRatings + testRatings",
            "Пользователи": train["user_id"].nunique(),
            "Объекты": pd.Index(train["item_id"].unique()).union(pd.Index(test["item_id"].unique())).size,
            "Оценки": len(train) + len(test),
        },
        *[
            {"Этап": name, "Пользователи": frame["user_id"].nunique(),
             "Объекты": frame["item_id"].nunique(), "Оценки": len(frame)}
            for name, frame in [
                ("Подвыборка, trainRatings", train), ("Подвыборка, testRatings", test),
                ("История H", history), ("Обучение аттрактивности A", attraction),
                ("Валидация V", validation),
            ]
        ],
        {
            "Этап": "История H в рабочем каталоге",
            "Пользователи": encoded_history["user"].nunique(),
            "Объекты": len(metadata), "Оценки": len(encoded_history),
        },
    ])
