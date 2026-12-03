# Детектор мебели по фото для риелторов

Автоматический детектор мебели и предметов интерьера на фотографиях помещений. Сервис выделяет объекты ограничивающими рамками, определяет их классы и возвращает результат в JSON. Это может использоваться для автоматизированного составления описаний помещений в риелторских системах и интеграции с другими сервисами.

## Содержание

- [Задача](#задача)
- [Данные](#данные)
- [Формат результатов](#формат-результатов)
- [Архитектура и технологии](#архитектура-и-технологии)
- [Установка](#установка)
- [Подготовка данных и обучение](#подготовка-данных-и-обучение)
- [Подготовка модели к эксплуатации](#подготовка-модели-к-эксплуатации)
- [Инференс и API](#инференс-и-api)
- [Запуск в Docker](#запуск-в-docker)
- [Проверка API](#проверка-api)
- [Метрики](#метрики)
- [Ограничения](#ограничения)

## Задача

На вход сервис получает фотографии помещений. На выходе для каждого изображения формируется результат обработки: статус, размер исходного изображения и список обнаруженных объектов с классами, уверенностью и координатами bounding box.

Система ориентирована на риелторские сценарии, где автоматическое обнаружение предметов интерьера может помочь формировать описание помещения. Для задачи важны точность классификации и локализации, но приоритет при оценке - полнота обнаружения (Recall): пропущенные объекты сложнее добавить вручную, чем удалить ошибочно обнаруженные.

## Данные

Для обучения используется датасет **HomeObjects-3K**:

- 2 689 изображений (2 285 тренировочных и 404 валидационных);
- размер архива около 390 МБ;
- разметка bounding boxes в формате YOLO;
- 12 классов: `bed`, `sofa`, `chair`, `table`, `lamp`, `tv`, `laptop`, `wardrobe`, `window`, `door`, `potted plant`, `photo frame`.

Источник и описание датасета: [HomeObjects-3K](https://docs.ultralytics.com/datasets/detect/homeobjects-3k).

В исходном датасете предусмотрено разделение на обучение и валидацию. Для настройки гиперпараметров и ранней остановки тренировочная часть дополнительно разделяется на 85% и 15% (`seed: 42`). Исходная валидационная часть из 404 изображений используется как тестовая (`split=test`) для итоговой оценки.

Датасет достаточно подготовлен для использования, однако реальные фотографии могут отличаться от изображений датасета условиями съёмки, освещением и видимостью объектов. Также учитывается возможный дисбаланс классов и размеров bounding boxes.

## Формат результатов

Для каждого изображения API возвращает:

- `image_id` - идентификатор изображения;
- `width`, `height` - размеры исходного изображения;
- `boxes` - обнаруженные объекты;
- `class_name` - текстовое название класса;
- `conf` - уверенность модели;
- `xyxy_norm` - нормализованные координаты рамки (`x1`, `y1`, `x2`, `y2`).

Координаты `xyxy_norm` представлены в нормализованном формате относительно исходного изображения.

## Архитектура и технологии

Проект включает пайплайн подготовки данных, обучения, экспортирования модели и инференса.

- **Python** - основной язык реализации.
- **uv** - управление зависимостями и окружением.
- **Hydra** - конфигурация параметров проекта, подготовки данных и обучения.
- **DVC** - управление данными и источником датасета.
- **MLflow** - запись параметров, метаданных и артефактов экспериментов.
- **ONNX** - формат экспортированной модели.
- **TensorRT** - вариант оптимизированного исполнения модели на совместимом GPU. Инференс обращается к CUDA напрямую через `cuda-bindings`, без PyTorch.
- **FastAPI + Uvicorn** - REST API для инференса.
- **ONNX Runtime** - исполнение ONNX-модели (для backend ONNX).
- **Docker** - контейнеры модельного сервиса (ONNX, CPU) и веб-интерфейса.

## Установка

### Требования

- Python 3.12 или новее (согласно `pyproject.toml`)
- [uv](https://docs.astral.sh/uv/)
- Node.js и npm - если требуется запуск web-интерфейса
- CUDA/GPU - для сценариев TensorRT
- Docker - для запуска в контейнере (необязательно)

### Python-окружение

Из корня репозитория команды выполняются через `uv run`: активировать `.venv` вручную не нужно.

Окружение сервиса:

```bash
uv sync --locked --extra serve
```

Тренировочное окружение:

```bash
uv sync --locked --extra train
```

Для установки дополнительных компонентов ориентируйтесь на extras и lock-файл проекта.

Если нужен ручной запуск без `uv run`, активируйте окружение:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# Linux / macOS
source ./.venv/bin/activate
```

### Установка хуков прекоммита (для разработки)

В начале инструменты из репозиториев python:

```bash
uv sync --dev
```

Для web установите `prettier` из `npm`:

```bash
cd web
npm install
```

Установите и запустите `pre-commit`:

```bash
uv run pre-commit install
uv run pre-commit run -a
```

### Web-интерфейс (необязательно)

Из корня репозитория:

```bash
uv sync --locked --extra web
```

## Подготовка данных и обучение

### Загрузка данных

```bash
uv run --locked --extra train room-detector download_data
```

Источник датасета и контрольная сумма архива задаются в DVC-файле `data/homeobjects-3K.zip.dvc`. Если архив отсутствует, загрузчик получает его из GitHub Releases, проверяет MD5 и распаковывает данные. При наличии архива повторная загрузка не требуется.

Подготовка данных также выполняется автоматически перед запуском обучения.

### Конфигурация

Параметры обучения задаются конфигурациями Hydra в `configs/`. Настройки приложения определяются в `src/room_furniture_detector/config.py`; значения могут переопределяться переменными окружения.

Пример проверки итоговой конфигурации без загрузки данных и запуска тренировки:

```bash
uv run --locked --extra train room-detector train --dry_run=True
```

Пример переопределения параметра:

```bash
uv run --locked --extra train room-detector train --dry_run=True --overrides="training.epochs=1"
```

### MLflow

По умолчанию tracking URI: `http://127.0.0.1:8080`.

Запустите сервер MLflow в отдельном терминале, если он ещё не запущен:

```bash
uv run --locked --extra train mlflow server --host 127.0.0.1 --port 8080
```

### Запуск обучения

```bash
uv run --locked --extra train room-detector train
```

Команда подготавливает данные и split-manifest, формирует конфигурацию датасета и запускает обучение. В MLflow сохраняются конфигурация, Git-метаданные и артефакты разделения данных.

## Подготовка модели к эксплуатации

Артефакты модели не хранятся в Git. Их загрузка осуществляется отдельной командой с проверкой SHA-256.

### Загрузка артефактов

ONNX:

```bash
uv run --locked --extra artifacts download-models --backend onnx
```

TensorRT (собрано под NVIDIA 2060 RTX CUDAv12):

```bash
uv run --locked --extra artifacts download-models --backend tensorrt
```

PyTorch:

```bash
uv run --locked --extra artifacts download-models --backend pt
```

Все доступные артефакты:

```bash
uv run --locked --extra artifacts download-models --backend all
```

### Экспорт в ONNX

Экспорт модели PT, заданной через `MODEL_PT_PATH`:

```bash
uv run --locked --extra train --extra export-onnx export-onnx
```

Экспортируемая модель имеет статический размер входа и batch size 1, NMS не включён в граф. После экспорта проверяется граф ONNX и возможность загрузки через ONNX Runtime.

### Экспорт в TensorRT

Экспорт выполняется на основе ONNX:

```bash
uv run --locked --extra train --extra export-tensorrt export-tensorrt
```

Для сборки TensorRT engine требуется доступная CUDA GPU. Экспортёр проверяет десериализацию engine и сохраняет метаданные сборки, включая хэши моделей, версии TensorRT и CUDA, а также сведения о GPU.

TensorRT engine зависит от среды и оборудования. При переносе на другую платформу или конфигурацию GPU может потребоваться пересборка из ONNX.

Экспортёры не перезаписывают существующие файлы автоматически.

### CLI: анализ данных, подготовка, оценка и одиночное предсказание

Дополнительные команды CLI реализованы через Fire:

```bash
# Анализ датасета (параметры data_dir и output_dir можно переопределять)
uv run --locked --extra train room-detector analyze

# Подготовка split-данных с конфигурацией Hydra
uv run --locked --extra train room-detector prepare_data

# Оценка модели, параметры можно переопределять, source_run_id задаёт MLflow run
uv run --locked --extra train room-detector test

# Предсказание на одном изображении PyTorch-моделью
uv run --locked --extra train room-detector predict --image="path/to/image.jpg"
```

Команда `predict` принимает параметры `image`, `weights`, `output`, `conf`, `imgsz`, `device` и `save_image`. Результат сохраняется в JSON в формате одиночного предсказания; при `save_image=True` также сохраняется изображение с визуализацией. Этот CLI использует PyTorch/Ultralytics, отдельно от REST API, который использует ONNX или TensorRT backend.

## Инференс и API

API предоставляет следующие endpoints:

| Метод | Endpoint | Назначение |
|---|---|---|
| `GET` | `/health` | Проверка доступности сервиса |
| `POST` | `/batches` | Отправка изображений на обработку |
| `GET` | `/batches/{batch_id}` | Получение статуса и результатов пакета |

### Запуск ONNX-сервиса

Скачайте ONNX-артефакт, если он ещё не доступен. Затем задайте backend и запустите сервис.

Windows PowerShell:

```powershell
$env:MODEL_BACKEND = "onnx"
uv run --locked --extra serve uvicorn room_furniture_detector.api:app --host 127.0.0.1 --port 8001 --workers 1
```

Linux / macOS:

```bash
export MODEL_BACKEND=onnx
uv run --locked --extra serve uvicorn room_furniture_detector.api:app --host 127.0.0.1 --port 8001 --workers 1
```

ONNX backend по умолчанию использует CPU.

### Запуск TensorRT-сервиса

Скачайте TensorRT-артефакт или соберите engine (см. выше). Затем задайте backend и запустите сервис.

Windows PowerShell:

```powershell
$env:MODEL_BACKEND = "tensorrt"
uv run --locked --extra serve --extra export-tensorrt uvicorn room_furniture_detector.api:app --host 127.0.0.1 --port 8001 --workers 1
```

Linux / macOS:

```bash
export MODEL_BACKEND=tensorrt
uv run --locked --extra serve --extra export-tensorrt uvicorn room_furniture_detector.api:app --host 127.0.0.1 --port 8001 --workers 1
```

TensorRT backend требует совместимого engine и доступной CUDA GPU. PyTorch для инференса не нужен.

### Отправка пакета

`POST /batches` принимает `multipart/form-data`:

- `files` - один или несколько файлов JPEG, PNG или WebP;
- `batch_id` - необязательный UUID пакета. Если не передан, сервис генерирует ID.

HTTP-ответ (код 200) содержит `batch_id`, `image_ids` и `status: "accepted"`. `image_ids` сохраняют порядок переданных файлов.

### Получение результатов

Запрашивайте `GET /batches/{batch_id}` до тех пор, пока `ready` не станет `true`.

Состояния пакета:

- `processing` - обработка продолжается (`ready=false`, `results=[]`);
- `done` - обработка завершена, результаты доступны;
- `failed` - обработка завершилась ошибкой, поле `error` содержит описание.

Результаты содержат размеры изображений и bbox с классом, confidence и нормализованными координатами. Обработка изображений внутри пакета выполняется последовательно; экспортированные модели используют tensor batch size 1.

Результаты хранятся ограниченное время согласно настройке `API_RESULT_TTL_SECONDS`. После истечения срока хранения и очистки пакет может стать недоступным (`404`).

### Настройки сервиса

Размер пакета, размер отдельных файлов, общий объём пакета, очередь, число сохраняемых пакетов и срок хранения результатов управляются настройками сервиса. В частности, конфигурацией управляются:

- `MODEL_BACKEND`
- `MODEL_ONNX_PATH`
- `MODEL_TENSORRT_PATH`
- `MODEL_CLASS_NAMES`
- `INFERENCE_IMGSZ`
- `INFERENCE_CONF`
- `INFERENCE_IOU`
- `INFERENCE_MAX_DET`
- `API_MAX_FILES`
- `API_MAX_UPLOAD_BYTES`
- `API_MAX_BATCH_BYTES`
- `API_QUEUE_SIZE`
- `API_MAX_STORED_BATCHES`
- `API_RESULT_TTL_SECONDS`

## Запуск в Docker

Проект содержит два образа: модельный сервис (`Dockerfile`, порт 8001) и веб-интерфейс (`Dockerfile.web`, порт 8000).

### Модельный сервис

Артефакты модели не хранятся в Git, но `Dockerfile` копирует их в образ при сборке. Поэтому перед сборкой скачайте оба файла в `models/`:

```bash
uv run --locked --extra artifacts download-models --backend onnx
# tensorrt соберите при помощи export команды, если серия карты не совпадает
uv run --locked --extra artifacts download-models --backend tensorrt
```

Соберите образ и запустите контейнер:

```bash
docker build -t room-furniture-detector-model .
docker run --rm -p 8001:8001 room-furniture-detector-model
```

Образ запускает ONNX backend на CPU. Файл TensorRT engine в образе есть, но используется только на совместимой GPU вне этого образа.

Параметры задаются переменными окружения (`-e`):

| Переменная | Значение по умолчанию |
|---|---|
| `MODEL_BACKEND` | `onnx` |
| `MODEL_ONNX_PATH` | `/app/models/furniture_detector.onnx` |
| `MODEL_HOST` | `0.0.0.0` |
| `MODEL_PORT` | `8001` |
| `MODEL_WORKERS_COUNT` | `1` |

Используйте один worker: очередь и результаты хранятся в памяти процесса.

Проверка сервиса (в PowerShell используйте `curl.exe`):

```bash
curl http://127.0.0.1:8001/health
```

### Веб-интерфейс

```bash
docker build -f Dockerfile.web -t room-furniture-detector-web .
docker run --rm -p 8000:8000 room-furniture-detector-web
```

Интерфейс откроется на [http://127.0.0.1:8000](http://127.0.0.1:8000). По умолчанию включён режим заглушки (`USE_MOCK=true`), модельный сервис не нужен.

### Веб-интерфейс вместе с модельным сервисом

Внутри контейнера `127.0.0.1` - это сам контейнер, поэтому адрес по умолчанию `MODEL_SERVICE_URL` не подключит веб-интерфейс к модельному сервису. Соедините контейнеры общей сетью и укажите имя контейнера.

Linux / macOS:

```bash
docker network create furniture-net
docker run -d --rm --name model --network furniture-net -p 8001:8001 room-furniture-detector-model
docker run --rm --network furniture-net -p 8000:8000 \
  -e USE_MOCK=false -e CHECK_HEALTH=true \
  -e MODEL_SERVICE_URL=http://model:8001 \
  room-furniture-detector-web
```

Windows PowerShell:

```powershell
docker network create furniture-net
docker run -d --rm --name model --network furniture-net -p 8001:8001 room-furniture-detector-model
docker run --rm --network furniture-net -p 8000:8000 `
  -e USE_MOCK=false -e CHECK_HEALTH=true `
  -e MODEL_SERVICE_URL=http://model:8001 `
  room-furniture-detector-web
```

Остановка:

```bash
docker stop model
docker network rm furniture-net
```

Для более удобного запуска сразу и сервиса и веба используйте compose файл:

```bash
docker compose up -d --build
```

Настройте параметры запуска в `.env` файле (как основу рекомендуется использовать `.env.examle`)

## Проверка API

Пример минимального smoke test на Python с использованием `httpx`:

```python
import time
from pathlib import Path

import httpx

images = [
    Path("data/images/val/living_room_10.jpg"),
    Path("data/images/val/living_room_1000.jpg"),
]

with httpx.Client(
    base_url="http://127.0.0.1:8001",
    timeout=120,
    trust_env=False,
) as client:
    files = [
        ("files", (path.name, path.read_bytes(), "image/jpeg"))
        for path in images
    ]

    response = client.post("/batches", files=files)
    response.raise_for_status()
    accepted = response.json()

    batch_id = accepted["batch_id"]
    for _ in range(120):
        response = client.get(f"/batches/{batch_id}")
        response.raise_for_status()
        result = response.json()

        if result["ready"]:
            print(result)
            if result["status"] != "done":
                raise RuntimeError(result.get("error"))
            break

        time.sleep(1)
    else:
        raise TimeoutError(f"Batch is not ready: {batch_id}")
```

## Метрики

Целевые метрики проекта пересмотрены по результатам экспериментов на HomeObjects-3K. Исходные цели были заданы до обучения моделей:

| Метрика | Целевое значение |
|---|---:|
| mAP@50 | > 0.65 |
| mAP@50–95 | > 0.55 |
| Recall | > 0.65 |
| Precision | > 0.65 |

Recall остаётся приоритетной метрикой, поскольку в сценарии формирования описаний помещений желательно обнаружить как можно больше предметов. Precision и Recall берутся из отчёта Ultralytics в точке максимального F1.

### Результаты на тестовой выборке

Тестовая выборка - 404 изображения, 3 470 объектов. Оценка выполнена Ultralytics (`yolo val`, `split=test`, `imgsz=832`, `conf=0.001`, `iou=0.7`) для PyTorch-весов `yolo11s_balanced832_nomosaic_ft`.

| Метрика | Бейзлайн (YOLO11n) | Основная модель (YOLO11s) | Цель |
|---|---:|---:|---:|
| Precision | 0.677 | 0.738 | > 0.65 |
| Recall | 0.634 | 0.708 | > 0.65 |
| mAP@50 | 0.690 | 0.743 | > 0.65 |
| mAP@50–95 | 0.479 | 0.540 | > 0.55 |

Основная модель достигает целевых значений по трём из четырёх метрик: Precision превышает цель на 0.038, mAP@50 — на 0.013, Recall — на 0.008. Значение Recall получено в точке максимального F1 и не является строгим Recall@50. Цель по mAP@50–95 (> 0.55) не достигнута: значение 0.540 ниже её на 0.010. По сравнению с бейзлайном YOLO11n прирост составляет +0.061 по Precision, +0.074 по Recall, +0.053 по mAP@50 и +0.061 по mAP@50–95.

Слабее всего детектируются классы window, lamp и wardrobe (mAP@50 0.539, 0.584 и 0.608). Классы laptop (4 объекта) и bed (22 объекта) малочисленны в тестовой выборке, поэтому их метрики статистически ненадёжны.

Метрики посчитаны для PyTorch-весов. Для ONNX и TensorRT backend с собственным постпроцессингом и рабочим порогом `INFERENCE_CONF=0.43` значения могут отличаться, особенно Recall.

## Ограничения

- Качество на реальных фотографиях может отличаться от качества на датасете из-за освещения, ракурсов, частичного перекрытия и других условий.
- Датасет может содержать дисбаланс классов и размеров объектов.
- TensorRT engine зависит от аппаратной и программной среды и может потребовать пересборки при переносе.
- В API очередь, пакетные записи и результаты хранятся в памяти процесса; они не сохраняются после перезапуска.
- Backend Triton на текущий момент не реализован.

### Ограничения загрузки и ошибки

Параметры ограничений задаются переменными окружения. Значения по умолчанию в текущей реализации:

- максимум 10 файлов в пакете (`API_MAX_FILES`);
- максимум 20 MiB на файл (`API_MAX_UPLOAD_BYTES`);
- максимум 50 MiB на пакет (`API_MAX_BATCH_BYTES`);
- максимум 25 000 000 пикселей на изображение (`API_MAX_IMAGE_PIXELS`);
- максимум 100 сохранённых пакетов (`API_MAX_STORED_BATCHES`);
- размер очереди - 8 пакетов (`API_QUEUE_SIZE`);
- срок хранения завершённых результатов - 3600 секунд (`API_RESULT_TTL_SECONDS`).

При ошибке запроса API возвращает JSON с полем `detail`. Возможные HTTP-коды в текущей реализации: `400` (валидация загрузки), `409` (дублирующий UUID), `503` (worker/ёмкость сервиса недоступны), `404` (пакет не найден или удалён).
Endpoint `/health` возвращает `503`, если worker остановлен.
