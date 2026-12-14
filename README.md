# VK MARCO Search & Ranking

Преддедлайновый V3 переранжирует кандидатов VK MARCO ансамблем пяти CatBoostRanker. Целевой файл воспроизведения — `results/submission_final_v3.csv`. Дедлайн сдачи на Kaggle — **6 декабря 2026 года, 23:59 МСК**.

| Версия | Dev nDCG@10 | Kaggle Public | Kaggle Private |
| --- | ---: | ---: | ---: |
| V3 (`E35.v3` в журнале) | 0.631410 | 0.62656 | 0.63197 |

Dev — значение из манифеста выбора весов на 2 182 запросах. Public и Private — результаты сдачи, сообщённые автором. Происхождение V3 и различие с E36 описаны в [отчёте об ансамбле](reports/v3.md). Исследования после дедлайна приведены в [отдельном отчёте](reports/post_deadline.md).

## Установка

Из корня релиза создайте виртуальное окружение на **CPython 3.13.12 x64**.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

В Linux используйте `.venv/bin/python` вместо `.\.venv\Scripts\python.exe`. Для инференса достаточно CPU. Версии пакетов зафиксированы в [requirements.txt](requirements.txt).

## Данные

Откройте страницу **финального проекта курса** по приглашению организаторов, примите условия соревнования и скачайте файлы со вкладки **Data**. Поместите их в `data/` или укажите свой каталог через `--data`. Проверьте, что заголовок `sample_submission.csv` — `ObjectId,Score`, а число строк данных — 63 546. Эта проверка помогает отличить комплект финального проекта от набора ДЗ по текстовому ранжированию. [Описание формата набора ДЗ на Kaggle](https://www.kaggle.com/competitions/text-ranking-homework-vk-ir-spring-2025/data)

| Файл | Содержимое |
| --- | --- |
| `vkmarco-docs.tsv` | Корпус с URL, заголовком и текстом документов, около 16,8 ГБ |
| `vkmarco-doctrain-queries.tsv` | Размечаемые запросы |
| `vkmarco-doctrain-qrels.tsv` | Градации релевантности документов |
| `vkmarco-doceval-queries.tsv` | Тестовые запросы |
| `objects.csv` | Соответствие тестовых пар и `ObjectId` |
| `sample_submission.csv` | Шаблон и порядок строк выдачи |

Если используется Kaggle CLI, подставьте идентификатор соревнования из адреса, выданного организаторами, и распакуйте архив в `data/`. [Документация команды `competitions download`](https://github.com/Kaggle/kaggle-cli/blob/main/docs/competitions.md#kaggle-competitions-download)

## Воспроизведение V3

Одна команда строит признаки и формирует CSV.

```powershell
.\.venv\Scripts\python.exe -B -u solution.py
```

Те же шаги можно выполнить по отдельности.

```powershell
.\.venv\Scripts\python.exe -B -u -m vkmarco.v3 prepare
.\.venv\Scripts\python.exe -B -u -m vkmarco.v3 replay
```

`prepare` читает корпус потоком, сохраняет кеш в `cache/` и формирует Parquet в `work/features/`. Для первого запуска предусмотрите около 8 ГиБ рабочего места сверх входных файлов. При наличии исторических Parquet передайте их родительский каталог через `replay --features <каталог>`. Для Test команда читает `schema.json` и `test.parquet` из `features_full_train`, `features_extended_full_train` и `features_domain_full_train`. Из папки данных на этом шаге нужен `sample_submission.csv`.

`replay` проверяет SHA-256 всех пяти моделей, пересчитывает скоры, проверяет содержимое CSV и завершится ошибкой при расхождении SHA-256 с [манифестом](artifacts/v3.json). При необходимости путь к выходному файлу задаётся аргументом `--submission`. Ожидаемая SHA-256 исходного V3 и результат фактической проверки приведены в [отчёте о проверке](reports/verification.md).

## Переобучение пяти моделей

После `prepare` запустите переобучение.

```powershell
.\.venv\Scripts\python.exe -B -u -m vkmarco.v3 train --refit-dir work/refit --submission results/submission_refit_v3.csv
```

Команда объединяет Fit, Dev и Holdout в 460 030 пар по 14 543 запросам и обучает пять моделей с фиксированным числом деревьев. Используется GPU, как в исходных экспериментах. Для повторного запуска укажите новый `--refit-dir`. Для запуска на CPU добавьте `--device CPU`. Из-за недетерминированности вычислений CatBoost на GPU переобученный ансамбль может дать другой CSV. Для побайтового воспроизведения сдачи используйте `replay` с сохранёнными `.cbm`. [Документация CatBoost](https://catboost.ai/docs/en/features/training-on-gpu)

## Проверки и размер релиза

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

Модели хранятся обычными бинарными файлами Git. Самая большая занимает 3 361 192 байта. Git LFS для файлов этого релиза не требуется. [Ограничения размера GitHub](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)
