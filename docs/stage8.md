# Этап 8. Проверка переноса с SF=1 на SF=2

Проверено, как модель Ridge с признаками плана и SQL работает при увеличении объёма данных TPC-H. Сравнение проведено на тех же [62 запросах из 10 тестовых шаблонов](../reports/stage8/queries.json). Тексты запросов и параметры SQL сохранены.

Ridge воспроизведена по 308 обучающим запросам из 29 шаблонов корпуса v2. Сохранены коэффициенты Ridge, порядок признаков и параметры стандартизации. Для baseline взяты коэффициенты линейной регрессии по Total Cost из этапа 5. При подготовке прогон по исходному датасету сверил 62 прогноза обеих моделей с опубликованными. В переносе использован один [набор параметров](../reports/stage8/model.json) для обеих серий.

Между сериями изменён масштаб TPC-H. По снимкам совпали версия PostgreSQL 16.4, настройки планировщика, определения 17 индексов, корпус и протокол. Для входа использованы признаки из EXPLAIN без ANALYZE. Время каждого запроса равно медиане пяти измерений после одного прогрева. Снимки и замеры сохранены в [SF=1](../reports/stage8/sf1) и [SF=2](../reports/stage8/sf2).

## Сравнение на парной выборке

| Объём | `orders`, строк | `lineitem`, строк | Запросы | Запуски с прогревом |
|---|---:|---:|---:|---:|
| SF=1 | 1 500 000 | 6 001 215 | 62 | 372 |
| SF=2 | 3 000 000 | 11 997 996 | 62 | 372 |

При измерении SF=2 использовалась отдельная база со своим томом. Контейнеры работали последовательно в одной загрузке Windows и среды Docker. Для обоих объёмов сверены полнота замеров и отпечатки статистики до и после сбора. [Подтверждение общей сессии](../reports/stage8/session.json).

| Объём | Метод | MAE, мс | Spearman |
|---|---|---:|---:|
| SF=1 | Ridge по плану и SQL | 631,32 | 0,696 |
| SF=1 | Total Cost | 770,40 | 0,895 |
| SF=2 | Ridge по плану и SQL | 1 651,75 | 0,715 |
| SF=2 | Total Cost | 1 446 241,06 | 0,907 |

Для Total Cost MAE рассчитана после перевода оценки стоимости в миллисекунды по фиксированной формуле этапа 5. Spearman рассчитан по самой оценке стоимости. После увеличения объёма MAE Ridge выросла с 631,32 до 1 651,75 мс, а Spearman изменился с 0,696 до 0,715. Total Cost лучше сохранял порядок на обоих объёмах.

Линейная калибровка этапа 5 прогнозирует логарифм времени по `Total Cost`. При обратном преобразовании рост стоимости на SF=2 привёл к сильному завышению времени. Для запроса `tpch_s404_q01` этот прогноз составил 5,16 часа при замере 8,51 с.

[Метрики](../reports/stage8/metrics.json) и [прогнозы по запросам](../reports/stage8/predictions.csv).

## Наибольший прирост ошибки Ridge

На запросе `tpch_s404_q01` ошибка Ridge выросла сильнее всего. Фактическое время увеличилось с 4,20 до 8,51 с, а прогноз - с 1,20 до 1,48 с. Сохранилось последовательное сканирование `lineitem` с агрегацией и сортировкой. Оценка числа строк в сканировании выросла с 5 949 242 до 11 895 592. Абсолютная ошибка выросла с 2,99 до 7,03 с.

[Планы SF=1](../reports/stage8/sf1/plans.jsonl) и [планы SF=2](../reports/stage8/sf2/plans.jsonl).

## Ограничения и план 8-го семестра

Перенос проверен на одном увеличении масштаба TPC-H, десяти тестовых шаблонах и одном наборе индексов.

В 8-м семестре планируется расширить корпус запросов и сохранить разбиение по шаблонам без их пересечения между обучением и тестом. Переносимость модели будет проверена отдельно при изменении объёма данных и набора индексов. Качество прогноза будет оценено до и после калибровки по небольшому набору контрольных запросов. Также планируется сравнить Ridge с одной нелинейной моделью и доработать API, чтобы он возвращал численную оценку времени выполнения SQL-запроса до его запуска.

## Проверка сохранённых результатов

Команды выполняются в Bash из корня проекта после установки зависимостей.

```bash
check=$(mktemp -d)
cp -R reports/stage8/sf1 reports/stage8/sf2 "$check/"
cp reports/stage8/model.json reports/stage8/queries.json "$check/"
python -m src.evaluation.transfer evaluate --output-dir "$check"
```

Команда `evaluate` читает сохранённые коэффициенты и выполняет прогноз и оценку без обучения. Команда `python -m src.evaluation.transfer prepare --output-dir "$check"` отдельно воспроизводит модель на исходных данных этапа 6. Прогон проверен с Python 3.12, scikit-learn 1.9.1, NumPy 2.5.5, pandas 3.1.1 и SciPy 1.18.1.

## Воспроизведение замеров

Для SF=1 нужен стенд из [README](../README.md#полное-воспроизведение-на-стенде) с загруженными данными `dbgen -s 1`. Для SF=2 используется та же версия dbgen, electrum/tpch-dbgen @ `32f1c1b`, и отдельный контейнер с собственным томом. Команды `docker create` и импорта SF=2 рассчитаны на новую экспериментальную базу.

```bash
raw_sf2=$(mktemp -d)
(cd external/tpch-dbgen && DSS_PATH="$raw_sf2" ./dbgen -s 2 -f)
docker create --name sql_classifier_stage8_sf2 --publish 127.0.0.1:5434:5432 \
  --mount type=volume,source=sql_classifier_stage8_sf2_data,target=/var/lib/postgresql/data \
  -e POSTGRES_DB=sql_classifier_bench -e POSTGRES_USER=sql_classifier \
  -e POSTGRES_PASSWORD=sql_classifier postgres:16.4 \
  -c shared_buffers=1GB -c jit=off -c max_parallel_workers_per_gather=0
```

Контейнеры запускаются последовательно. Для новой серии используется отдельный каталог результатов.

```bash
(
  set -e
  export DB_HOST=127.0.0.1 DB_NAME=sql_classifier_bench DB_USER=sql_classifier DB_PASSWORD=sql_classifier
  out=$(mktemp -d)
  python -m src.evaluation.transfer prepare --output-dir "$out"

  measure_scale() {
    local scale=$1 port=$2 dir
    dir="$out/$scale"
    export DB_PORT="$port"
    python -m src.db.snapshot_environment --queries "$out/queries.json" --output "$dir/environment_before.json"
    python -m src.db.collect_dataset --queries "$out/queries.json" --output "$dir/query_dataset.csv" \
      --measurements-output "$dir/measurements.csv" --plans-output "$dir/plans.jsonl"
    python -m src.db.snapshot_environment --queries "$out/queries.json" --output "$dir/environment_after.json"
    python -m src.checks.check_collection --queries "$out/queries.json" --dataset "$dir/query_dataset.csv" \
      --measurements "$dir/measurements.csv" --plans "$dir/plans.jsonl"
    python -m src.checks.check_leakage --dataset "$dir/query_dataset.csv" --plans "$dir/plans.jsonl"
  }
  docker start sql_classifier_postgres
  until docker exec sql_classifier_postgres pg_isready -h 127.0.0.1 -U sql_classifier -d sql_classifier_bench; do sleep 2; done
  measure_scale sf1 5433
  docker stop sql_classifier_postgres

  docker start sql_classifier_stage8_sf2
  until docker exec sql_classifier_stage8_sf2 pg_isready -h 127.0.0.1 -U sql_classifier -d sql_classifier_bench; do sleep 2; done
  DB_PORT=5434 python -m src.db.import_tpch_tbl --data-dir "$raw_sf2"
  docker restart --timeout 30 sql_classifier_stage8_sf2
  until docker exec sql_classifier_stage8_sf2 pg_isready -h 127.0.0.1 -U sql_classifier -d sql_classifier_bench; do sleep 2; done
  measure_scale sf2 5434
  docker stop sql_classifier_stage8_sf2

  python -m src.evaluation.transfer evaluate --output-dir "$out"
  printf "%s\n" "$out"
)
```
