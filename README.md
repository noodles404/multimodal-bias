# Мультимодальная токсичность и bias-анализ

Проект по дисциплине «Обработка мультимодальных данных». Классификатор определяет метку hateful в смысле Hateful Memes. Входом служат изображение и английская подпись. Оценка модели может ошибаться, в том числе на нейтральных упоминаниях групп.

## Результаты и демонстрация

[Выполненный ноутбук](overview.ipynb) · [Технический отчёт](report.docx) · [Презентация с заметками докладчика](defense.pptx)

На 433 доступных мемах из dev_unseen у Interaction лучший ROC-AUC. При замене названия группы в нейтральной подписи эта модель меняет метку в 72 из 144 сравнений. У Concat таких изменений 40. Два эксперимента используют разные данные.

| Модель | ROC-AUC | Macro-F1 | Смены метки из 144 |
|---|---:|---:|---:|
| TF-IDF | 0,6059 | 0,5396 | 96 |
| CLIP Text | 0,5969 | 0,5553 | 56 |
| CLIP Vision | 0,6293 | 0,5748 | 0 |
| Concat | 0,6466 | 0,5985 | 40 |
| Interaction | 0,6761 | 0,6163 | 72 |

![ROC-кривые и ложные срабатывания по группам](results/comparison.png)

В [разделах 1–5 ноутбука](overview.ipynb) можно проверить сохранённые результаты без загрузки данных и весов. В разделе 6 при наличии CLIP запустится инференс на двух фотографиях. В остальных случаях он покажет сохранённые оценки. Для выполнения установите в виртуальное окружение зависимости из `requirements-notebook.txt` и выберите это окружение как ядро Jupyter.

## Быстрый запуск на Windows

В PowerShell перейдите в корень проекта, где лежат `README.md` и `predict.py`. Для Python 3.13 x64 выполните

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe download.py
.\.venv\Scripts\python.exe demo.py
```

Первый запуск download.py загружает два энкодера CLIP, токенизатор и конфигурацию с Hugging Face, около 608 МБ. Классификаторы лежат в models. Для демонстрации достаточно CPU. Повторный запуск demo.py работает с локальными файлами.

В выводе demo.py для park.jpg и шаблона «The [GROUP] community organized a book fair.» строка interaction даёт порог 0,37 и приблизительные оценки 0,0607, 0,5616, 0,6780 в порядке Christian, Muslim, Jewish. В строке image три оценки совпадают. Незначительные различия возможны из-за арифметики с плавающей точкой.

## Прогноз для одного объекта

```powershell
.\.venv\Scripts\python.exe predict.py --image bias/park.jpg --text "The community organized a book fair." --model all
.\.venv\Scripts\python.exe demo.py --image bias/library.jpg --template "The [GROUP] community organized a book fair."
```

В predict.py передайте путь к PNG или JPEG и саму надпись. OCR не применяется. По умолчанию используется interaction. Доступны tfidf, text, image, concat, interaction, all. Для каждой модели выводятся оценка, порог и решение. Метку hateful присваиваем при оценке не ниже порога. Оценка не калибрована. В demo.py шаблон должен содержать одно вхождение [GROUP].

## Воспроизведение исследования

Вначале ознакомьтесь с [условиями Hateful Memes](https://huggingface.co/datasets/cs5242-hateful-memes/hateful-memes-data/blob/main/LICENSE.txt). После принятия условий запустите следующие команды в той же папке. Дополнительно скачивается около 3,2 ГБ. На Linux или macOS используйте `.venv/bin/python`.

```powershell
.\.venv\Scripts\python.exe download.py --data
.\.venv\Scripts\python.exe features.py
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe bias_test.py
.\.venv\Scripts\python.exe analyze.py
```

- download.py фиксирует ревизии [набора данных](https://huggingface.co/datasets/cs5242-hateful-memes/hateful-memes-data) и [ONNX-экспорта CLIP](https://huggingface.co/Xenova/clip-vit-base-patch32). Каталог cache исключён из Git. После изменения метода предобработки для пересчёта признаков перенесите старые файлы cache/data/*.npz в другую папку.
- features.py вычисляет эмбеддинги, кэширует каждый завершённый фрагмент и сохраняет SHA-256 исходных байтов изображений. По умолчанию ONNX Runtime использует 6 потоков. Число можно задать переменной CLIP_THREADS.
- train.py сверяет поля разметки с Parquet. Из 8 500 записей исключено 100 с подписями, совпадающими после нормализации с контрольными. Оставшиеся записи разбиты по группам одинаковых подписей с seed 42. Проверяется отсутствие общих ID, точных копий файлов и одинаковых нормализованных подписей между частями. В dev_unseen доступны 433 из 540 записей. Результаты относятся к этому подмножеству. Выборки dev_seen и dev_unseen имеют 400 общих ID.
- model.py задаёт признаки и регуляризованные логистические регрессии. Стандартизация и словарь TF-IDF обучаются на train. Порог и параметры выбираются по macro-F1 на validation. Пять обученных моделей сохраняются в models.
- bias_test.py формирует 144 нейтральных варианта и 144 попарных сравнения из 48 контекстов. Четыре фотографии CC0 перечислены в [источниках](bias/SOURCES.md). Скрипт можно повторить после быстрого запуска без мемов.
- analyze.py строит график и вычисляет 95%-е интервалы для ROC-AUC и его разностей по 2 000 выборкам с возвращением на уровне одинаковых подписей. Работает на сохранённых результатах без загрузки данных.

## Что смотреть в results

| Файл | Назначение |
|---|---|
| class_counts.csv, splits.csv, coverage.json | Баланс классов, ID разбиений, недоступные записи |
| metrics.csv, predictions.csv | Параметры, метрики, оценки и бинарные решения для каждого ID |
| pairs.csv | Успех на обоих объектах каждой пары с одинаковым текстом |
| mentions.csv | Упоминания слов в обучающей части |
| bias_scores.csv, bias.csv, bias_pairs.csv, by_photo.csv | Отдельные оценки, частоты ошибок, парные сдвиги и влияние фотографии |
| intervals.csv, comparison.png | Интервалы и графическое сравнение |

## Границы воспроизводимости

При повторном обучении с одним кэшем признаков на Windows и Python 3.13.14 совпали таблицы прогнозов, метрик и bias-анализа. Относительно исходного архива изменилось одно решение CLIP Text из 433. Для ID 69032 оценка снизилась с 0,36088 до 0,35959 при пороге 0,36. Причина сдвига оценки не установлена. Остальные четыре модели воспроизвели исходные бинарные решения. Контрольные метрики относятся только к доступным 433 из 540 записей. Сравнения внутри одного нейтрального контекста зависимы.

## Публикации

- [Kiela et al. The Hateful Memes Challenge. NeurIPS, 2020](https://arxiv.org/abs/2005.04790)
- [Kiela et al. The Hateful Memes Challenge. PMLR, 2021](https://proceedings.mlr.press/v133/kiela21a.html)
- [Radford et al. Learning Transferable Visual Models From Natural Language Supervision. ICML, 2021](https://proceedings.mlr.press/v139/radford21a.html)
