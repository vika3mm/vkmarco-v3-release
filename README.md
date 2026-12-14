# VK MARCO Search & Ranking

Финальный проект по курсу „Информационный поиск и ранжирование“, НИУ ВШЭ, 2026

В проекте решали задачу переранжирования заданных кандидатов VK MARCO для каждого поискового запроса. Команда `python solution.py` воспроизводит преддедлайновый сабмит **E35.v3** в файле `results/submission_final_v3.csv`. [Соревнование на Kaggle](https://www.kaggle.com/competitions/search-project-vk-ir-hse-fall-2026)

| Версия | Dev nDCG@10 | Kaggle Public | Kaggle Private |
| --- | ---: | ---: | ---: |
| **E35.v3** | **0.631410** | **0.62656** | **0.63197** |

## Данные и модель

Скачайте файлы со вкладки **Data** соревнования и распакуйте их в `data/`. Нужны `vkmarco-docs.tsv` с URL, заголовками и текстами документов, файлы `vkmarco-doctrain-queries.tsv` и `vkmarco-doctrain-qrels.tsv` с обучающими запросами и релевантностями, а также `vkmarco-doceval-queries.tsv`, `objects.csv` и `sample_submission.csv` для Test. Полный размеченный набор содержит 14 543 запроса. В Test 63 546 пар «запрос — документ».

Модели используют BM25 и BM25F, частоты и покрытия слов запроса, относительные признаки внутри запроса, варианты ё/е и Snowball, позиционные признаки и лучший фрагмент Body. Отдельные группы описывают текстовое и символьное сходство, совпадения в URL и статистики хоста и сайта.

Для ансамбля обучили пять CatBoostRanker с YetiRank. `E19.all` использует 153 признака и имеет наибольший вес. `E23`, `E27.seed`, `E34.depth6` и `E34.seed101` используют по 165 признаков, включая доменные. Скоры каждой модели нормируются внутри `QueryId` и складываются с фиксированными весами. Для предсказаний достаточно CPU. [Параметры моделей и формула ансамбля](REPRODUCIBILITY.md)

## Запуск

Создайте окружение с Python 3.13.12.

```bash
python -m venv .venv
```

Активируйте его через `.\.venv\Scripts\Activate.ps1` в PowerShell или `source .venv/bin/activate` в Bash. Установите зависимости и запустите решение из корня репозитория.

```bash
python -m pip install -r requirements.txt
python solution.py
```

При первом запуске `solution.py` строит таблицы признаков, затем загружает сохранённые модели и формирует CSV в порядке шаблона Kaggle. Если признаки уже готовы в каталоге `work/features/`, запустите `python solution.py replay`.

## Переобучение

После запуска `solution.py` таблицы готовы для переобучения пяти ранкеров на всех размеченных запросах. По умолчанию используется GPU. Для CPU добавьте `--device CPU`.

```bash
python solution.py train --refit-dir work/refit --submission results/submission_refit_v3.csv
```

## Структура репозитория

| Путь | Содержимое |
| --- | --- |
| `solution.py`, `vkmarco/` | Подготовка признаков, обучение, инференс и экспорт |
| `models/`, `artifacts/v3.json` | Пять сохранённых моделей, порядок признаков и веса ансамбля |
| `tests/` | Проверки метрики и генерации признаков |
| [EXPERIMENTS.md](EXPERIMENTS.md) | От BM25 до E35.v3, включая варианты без улучшения |
| [ADDITIONAL_EXPERIMENTS.md](ADDITIONAL_EXPERIMENTS.md) | Исследования после фиксации V3 и поздние результаты |
| [REPRODUCIBILITY.md](REPRODUCIBILITY.md) | Разбиение, конфигурации, команды и результаты проверок |
