# Данные и запуск

Шурышкин Иван Николаевич

Используем [архив Дзена из задания](https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=0). В `user_ratings.gz` лежат пользовательские оценки 0 и 1 по двум частям, `trainRatings` и `testRatings`. В `item_meta.gz` находятся заголовки и тексты статей. Готовые данные и веса моделей в репозиторий не входят.

Из корня репозитория выполните команды ниже. Для зависимостей используйте Python 3.12. Архив и два извлечённых файла вместе занимают около 1,5 ГиБ.

```bash
cd hw2
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p data
curl -fL 'https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=1' -o data/zen_dataset.tar.gz
tar -xzf data/zen_dataset.tar.gz -C data zen_dataset/user_ratings.gz zen_dataset/item_meta.gz
python -m notebook experiments.ipynb
```

В открытом ноутбуке запустите ячейки сверху вниз. Если файлы уже скачаны, измените `DATA_PATH` в первой ячейке на папку, где лежат оба файла `.gz`.

При первом запуске загрузится [зафиксированная версия RuBERT-tiny2](https://huggingface.co/cointegrated/rubert-tiny2/tree/e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae). Если эта модель уже сохранена локально, перед запуском Jupyter задайте переменную окружения `ZEN_ENCODER_PATH` с путём к её папке. Токенизатор и веса в формате `safetensors` должны лежать в этой папке.
