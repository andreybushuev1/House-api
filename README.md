# Housing Price Predictor

FastAPI-приложение для предсказания цены квартиры в Москве на основе линейной регрессии (PyTorch `nn.Linear`).

## Структура проекта

```
housing_api/
├── train.py              # обучение модели и сохранение артефактов
├── main.py               # FastAPI сервер
├── requirements.txt
├── static/
│   └── index.html        # HTML-форма для ввода данных
└── artifacts/            # генерируется после train.py
    ├── model.pt
    ├── scaler_X.pkl
    ├── scaler_y.pkl
    └── feature_names.json
```

## Быстрый старт

### 1. Установить зависимости

```bash
pip install -r requirements.txt
```

### 2. Обучить модель

Ожидается, что `housing.csv` лежит в `../Машинное обучение/housing.csv` (относительно папки `housing_api`).

```bash
python train.py
```

После обучения в папке `artifacts/` появятся веса модели и скейлеры.

### 3. Запустить сервер

```bash
python -m uvicorn main:app --reload --port 8000
```

Открыть в браузере: [http://localhost:8000](http://localhost:8000)

## API

| Метод | Путь | Описание |
|-------|------|----------|
| `GET` | `/` | HTML-форма |
| `POST` | `/predict` | Предсказание цены |
| `GET` | `/docs` | Swagger UI |
| `GET` | `/features` | Список признаков |

### POST /predict

**Запрос:**
```json
{
  "full_sq": 50,
  "life_sq": 30,
  "floor": 5,
  "max_floor": 12,
  "build_year": 1990,
  "num_room": 2,
  "kitch_sq": 10,
  "area_m": 5000000,
  "metro_min_walk": 15,
  "metro_km_walk": 1.2,
  ...
}
```

**Ответ:**
```json
{
  "price": 7478949.5,
  "price_formatted": "7 478 950 руб."
}
```

## Признаки модели (31 штука)

| Группа | Признаки |
|--------|----------|
| Квартира | `full_sq`, `life_sq`, `kitch_sq`, `floor`, `max_floor`, `num_room`, `build_year` |
| Расположение | `area_m`, `mkad_km`, `kremlin_km`, `metro_min_walk`, `metro_km_walk`, `metro_min_avto`, `metro_km_avto` |
| Экология | `green_part_1000`, `prom_part_1000`, `green_zone_part`, `indust_part` |
| Инфраструктура | `office_count_1000`, `trc_count_1000`, `leisure_count_1000` |
| Социальная | `preschool`, `school`, `healthcare`, `shopping`, `office` |
| Демография | `elder`, `young`, `work`, `0_6_age`, `7_14_age` |

## Метрики модели

| Метрика | Значение |
|---------|----------|
| Test MSE (норм.) | 0.5458 |
| MAE | ~1 889 000 руб. |
