# Раннее прогнозирование пробок на METR-LA

Оцениваем вероятность начала устойчивого замедления в ближайшие 30 минут
для участка дороги, на котором движение сейчас свободное. Проверяем пользу
локальной истории, дорожных соседей и флагов аномалий. Определение цели и
протокол оценки описаны в [PROJECT.md](PROJECT.md).

## Данные

METR-LA содержит пятиминутные измерения скорости в милях в час с 207 датчиков
округа Лос-Анджелес за март–июнь 2012 года. Скачайте `metr-la.h5` по ссылке
авторов DCRNN и положите в `data/metr-la.h5`.
[Исходные измерения DCRNN](https://drive.google.com/drive/folders/10FOTa6HXPqX8Pf5WRoRwcFnW9BrNZEIX)

Для признаков соседей используем направленные дорожные расстояния.
[Таблица расстояний DCRNN](https://github.com/liyaguang/DCRNN/blob/master/data/sensor_graph/distances_la_2012.csv)

## Установка

Из корня репозитория, с Python 3.9–3.12:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Общие пути этапа 2

| Путь | Назначение |
| --- | --- |
| `data/metr-la.h5` | Исходные замеры |
| `data/processed/metr_la.parquet` | Общая таблица с признаками, целью и разбиением |
| `src/baseline.py` | Общий код логистической регрессии |
| `notebooks/01_preprocessing.ipynb` | Проверка данных, разметка и построение общей таблицы |
| `notebooks/02_baseline.ipynb` | Обучение и оценка базовых моделей |
| `notebooks/03_anomalies.ipynb` | Детекторы аномалий и оценка пользы их флагов |

Общий код размещаем в `src/`, эксперименты в `notebooks/`, локальные
результаты в `data/processed/`. Git игнорирует исходные и сгенерированные данные.

## Распределение работы

- Участник 1 проверяет данные, строит цель, локальные признаки и временное разбиение.
- Участник 2 готовит дорожный граф и проверяет пользу входящих и исходящих соседей.
- Участник 3 готовит общий бейзлайн, обучает модели и оценивает прогнозы по строкам и эпизодам.
- Ответственный за каркас согласует пути и зависимости, сравнивает детекторы и оценивает флаги аномалий.

## Воспроизведение эксперимента с аномалиями

Команды выполняются из корня после добавления файлов ветки
`stage2/anomalies` и установки зависимостей. Для локального прогона
без готовой общей таблицы соберите её из HDF5. Скрипт сохраняет
существующий Parquet и завершится с ошибкой, если выходной файл уже есть.

```bash
source .venv/bin/activate
curl -fLsS https://raw.githubusercontent.com/liyaguang/DCRNN/master/data/sensor_graph/distances_la_2012.csv -o data/distances_la_2012.csv
python -m src.prepare_metr_la
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 notebooks/03_anomalies.ipynb
```

Ноутбук сохраняет графики и метрики прямо в `03_anomalies.ipynb`.
Граф нужен для ретроспективной интерпретации примеров. Флаги и логистическая
регрессия используют локальную историю датчика.

## Календарный baseline и логистическая регрессия

Автор реализации — Maksim Maminev. Метрики в репозитории воспроизведены
на локальной таблице, собранной по PROJECT.md. После получения таблицы
участника 1 обновите метрики на ней.

После появления общей таблицы от участника 1 запускайте из корня репозитория:

```bash
python -m src.baseline
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 notebooks/02_baseline.ipynb
```

В `results/baseline_metrics.json` сохраняются AP, доля положительного класса,
число объектов для validation и test, выбранный по validation коэффициент `C`
и полный список проверенных значений `C`. В ноутбуке показано сравнение
календарной модели со скоростной историей. Обе используют одни и те же строки
из `data/processed/metr_la.parquet` и готовые столбцы `y`, `split`.

Чтобы проверить дополнительный числовой или бинарный признак, добавьте столбец
в общую таблицу (без изменения `y`, `split` и состава строк), затем выполните:

```bash
python -m src.baseline --extra-features flag_if --metrics results/flag_if_metrics.json
```

Для нескольких признаков используйте `--extra-features flag_if flag_mad`.
В коде доступен интерфейс `make_model(extra_features=(), features=None, c=1.0)`
для встраивания в эксперименты и `run_experiment(table, extra_features=(),
c_values=(0.1, 1.0, 10.0))` для полного сравнения. Преобразования обучаются
на train, `C` подбирается на validation; тест не участвует в выборе модели.

## Сравнение моделей на этапе 3

Эксперимент использует общую таблицу из `stage2/eda` (`cb67625`).
Если таблицы ещё нет, положите исходный файл в `data/metr-la.h5` и
соберите её из корня репозитория после установки зависимостей:

```bash
git fetch origin stage2/eda
git show cb67625:src/prepare_metr_la.py | python -
python -u -m src.compare_models
```

Скрипт обучает календарный бейзлайн, логистическую регрессию и CatBoost.
Все варианты используют одни и те же строки train и validation. Подбор
идёт по Average Precision на validation. У лучшей конфигурации CatBoost
дополнительно проверяется вклад локальной истории скоростей.

Настройки и AP каждого прогона сохранены в
[`results/stage3_validation.json`](results/stage3_validation.json).
Таблица сравнения и выводы находятся в
[`notebooks/05_model_selection.ipynb`](notebooks/05_model_selection.ipynb).
