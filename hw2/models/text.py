import os

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


ENCODER_NAME = "cointegrated/rubert-tiny2"
ENCODER_REVISION = "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae"


def title_features(titles, dimensions=48, seed=42):
    # Символьные фрагменты помогают сопоставить разные формы одного слова в заголовках
    vectorizer = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=35_000,
        dtype=np.float32, sublinear_tf=True,
    )
    sparse_titles = vectorizer.fit_transform(titles)
    svd = TruncatedSVD(n_components=dimensions, random_state=seed)
    # Нормируем после SVD, чтобы поиск соседей мог использовать скалярное произведение
    dense_titles = normalize(svd.fit_transform(sparse_titles))
    return sparse_titles, dense_titles


def full_text_features(texts):
    # Слова и пары соседних слов используем для автоматической разметки релевантности
    return TfidfVectorizer(
        ngram_range=(1, 2), min_df=3, max_features=55_000,
        dtype=np.float32, sublinear_tf=True,
    ).fit_transform(texts)


def sparse_cosines(vectors, first, second, batch_size=4096):
    scores = np.empty(len(first), dtype=np.float32)
    for start in range(0, len(first), batch_size):
        batch = slice(start, start + batch_size)
        # TF-IDF уже нормирован. Считаем косинусы только для переданных пар
        a = vectors[first[batch]]
        b = vectors[second[batch]]
        scores[batch] = np.asarray(a.multiply(b).sum(axis=1)).ravel()
    return scores


def dense_cosines(vectors, first, second, batch_size=8192):
    scores = np.empty(len(first), dtype=np.float32)
    for start in range(0, len(first), batch_size):
        batch = slice(start, start + batch_size)
        # Умножаем только соответствующие строки, без матрицы всех попарных сходств
        scores[batch] = np.einsum("ij,ij->i", vectors[first[batch]], vectors[second[batch]])
    return scores


def encode_full_texts(texts, batch_size=128, max_length=96):
    import torch
    from transformers import AutoModel, AutoTokenizer

    # По умолчанию фиксируем ревизию модели. Локальная копия нужна для запуска без скачивания
    model_name = os.environ.get("ZEN_ENCODER_PATH", ENCODER_NAME)
    revision = ENCODER_REVISION if model_name == ENCODER_NAME else None
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
    model = AutoModel.from_pretrained(model_name, revision=revision, use_safetensors=True).eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    parts = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            # Дополняем строки до длины самого длинного примера в блоке и соблюдаем лимит токенов
            inputs = tokenizer(
                texts[start:start + batch_size], return_tensors="pt",
                padding=True, truncation=True, max_length=max_length,
            ).to(device)
            # Представление CLS служит вектором статьи. После нормировки сравниваем по косинусу
            cls = model(**inputs).last_hidden_state[:, 0]
            parts.append(torch.nn.functional.normalize(cls, dim=1).cpu().numpy())
    return np.concatenate(parts)
