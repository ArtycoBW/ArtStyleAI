---
title: ArtStyle AI
emoji: 🎨
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 4.0.0
app_file: app.py
pinned: false
---

# ArtStyle AI

Проект для классификации художественного стиля изображения и переноса стиля на пользовательское фото.

## Быстрый старт

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Для локального запуска нужен `Python 3.10` или `Python 3.11`.

## Структура

- `src/` код моделей, обучения, оценки и интерфейса
- `app.py` точка входа для локального запуска и Hugging Face Spaces
- `app/app.py` совместимая точка входа для запуска из подпапки
- `notebooks/` ноутбуки по этапам CRISP-DM
- `results/` артефакты экспериментов

## Переменные окружения

- `ARTSTYLE_MODEL_PATH` путь к весам классификатора, по умолчанию `models/classifier_best.pth`

## Данные для демо

Для вкладки переноса стиля приложение ищет образцы в `data/samples/` с именами:

- `impressionism.jpg`
- `realism.jpg`
- `romanticism.jpg`
- `expressionism.jpg`
- `post-impressionism.jpg`
- `cubism.jpg`
- `art_nouveau.jpg`

## Деплой на Hugging Face Spaces

1. Создайте Space с SDK `Gradio`.
2. Загрузите в репозиторий `app.py`, `requirements.txt`, `README.md`, `src/`, `data/samples/`.
3. Передайте веса модели через `ARTSTYLE_MODEL_PATH` или скачайте их в `models/classifier_best.pth`.
