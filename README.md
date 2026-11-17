# PAD ML product — ДЗ №2

Проект из ДЗ №1: Python 3.11, uv, Ruff, strict mypy, pre-commit и GitHub Actions.
Рабочая среда — Linux/macOS; на Windows используйте WSL2 с Docker Desktop.

## Данные

```bash
cp .env.example .env
make setup
make check
make test
make s3-up
make ingest
make data
```

Нужны Git, uv, make и Docker с Compose v2. `make setup` устанавливает зависимости
из `uv.lock` и git hooks. В `.env` задаются адреса, порты, бакет и ключи S3;
примерные ключи подходят только для локальной разработки. Консоль RustFS:
http://localhost:9001, S3 API: http://localhost:9000. Порты доступны только локально.
Бакет создаётся автоматически. `make s3-down` останавливает контейнеры,
именованный volume сохраняет данные. Обе домашки используют один Compose project
`pad-ml-product`, поэтому ДЗ №3 видит данные ДЗ №2.

`make ingest` скачивает официальный Python-архив CIFAR-10 и сохраняет его байты
в `s3://cifar10/raw/cifar-10-python.tar.gz`. Повторный запуск проверяет наличие
объекта и не скачивает/не загружает его заново. Условная запись `If-None-Match: *`
защищает от перезаписи, в том числе при конкурирующих запусках.

`make data` выполняет download → convert → split → stats → publish.
После него в `processed/cifar10/v1/` находятся 60000 PNG в `images/`,
`annotations/{train,val,test}.json`, `stats.json`, `manifest.json` и служебная
`_reservation.json`. Manifest публикуется последним и означает завершённую версию.
Он содержит число объектов по выборкам, размеры и SHA-256 разметок и статистик,
seed, val_size, версию и git-коммит. Каждый PNG имеет SHA-256 в разметке.
Статистики — population std и mean RGB в диапазоне [0,1], только по train.

Повторная публикация существующей версии завершается ошибкой. Частично
опубликованная версия также занята: после сбоя используйте новую версию.

```bash
make data DATA_ARGS="--version v2 --seed 123 --val-size 5000"
# Каждый шаг доступен отдельно:
uv run python -m pad_ml_product_mbb.data.download --config configs/data.json
uv run python -m pad_ml_product_mbb.data.convert --config configs/data.json
uv run python -m pad_ml_product_mbb.data.split --config configs/data.json
uv run python -m pad_ml_product_mbb.data.stats --config configs/data.json
uv run python -m pad_ml_product_mbb.data.publish --config configs/data.json
```

`train_full.json` — промежуточная разметка для воспроизводимого разбиения;
при публикации она переносится за пределы публикуемой папки. Для повторного
самостоятельного split после publish сначала выполните convert.

### Карточка датасета

Источник: [официальный CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html),
Alex Krizhevsky, Vinod Nair, Geoffrey Hinton. 60000 RGB-изображений 32×32,
10 классов: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck.
Исходный train — 50000, test — 10000. Разбиение с seed=42:
train 45000, val 5000, test 10000; стратификация даёт 4500/500/1000 на класс.
Test не изменяется; изображения val сохраняют исходные train image_id.

Ограничения: низкое разрешение, неоднозначные изображения, узкий набор классов;
качество на CIFAR не доказывает переносимость на реальные фотографии.
Архив содержит pickle: открываем только известные члены архива после проверки
официальной MD5 `c58f30108f718f92721af3b95e74349a`; скачивание идёт по HTTPS.
MD5 здесь — опубликованный идентификатор исходного файла, а SHA-256 используется
для контроля выходных файлов. Данные, секреты и виртуальные окружения не коммитятся.

## Проверки

`make check` — Ruff и strict mypy. `make test` проверяет воспроизводимость и
стратификацию разбиения, отсутствие пересечения, статистики только по train и
отклонение архива с неверной контрольной суммой. CI выполняет те же команды.

Фактический прогон 18.11.2026 завершён: в S3 опубликовано 60006 объектов
(60000 PNG и 6 файлов метаданных/служебных файлов). Проверены SHA-256 всех PNG,
размеры и хеши разметок, отсутствие пересечений и полнота разбиения, чтение
контрольных PNG обратно из S3, неизменность исходного архива. Повторный ingest
ничего не скачивает; повторный data отклоняет существующую v1.
Подробности: [отчёт проверки](reports/data_validation.json) и
[manifest](reports/data_manifest.json). `make setup`, `make check` и 3 теста прошли.

Обработка выполнена в Linux-контейнере с исходниками ДЗ №2. На этой машине
полные локальные PNG лежат в Docker-volume `pad-ml-product_processing-data`,
путь `/app/data/processed/v1`; опубликованная версия доступна через S3.
При обычном запуске `make data` в Linux/WSL файлы появляются в `data/processed/v1`.

Для проверки с чистого листа используйте отдельное значение COMPOSE_PROJECT_NAME
в `.env` и новую локальную output-папку в конфиге — это сохраняет прежние данные.
