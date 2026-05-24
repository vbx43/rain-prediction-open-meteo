# ================================
# БЛОК 1. ІМПОРТ БІБЛІОТЕК
# ================================

# Робота з HTTP-запитами до API Open-Meteo
import requests

# Робота з табличними даними
import pandas as pd
import numpy as np

# Робота з датами
from datetime import datetime, timedelta

# Візуалізація (за бажанням, можна використати і в Jupyter, і в Streamlit)
import matplotlib.pyplot as plt
import seaborn as sns

# Метрики та моделі машинного навчання
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

# Моделі класифікації
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

# Щоб не було зайвих попереджень
import warnings
warnings.filterwarnings("ignore")


# ================================
# БЛОК 2. ФУНКЦІЯ ДЛЯ ПОШУКУ КООРДИНАТ МІСТА
# ================================

def get_coordinates_by_city(city_name):
    """
    Отримує координати міста через Geocoding API Open-Meteo.

    Параметри:
        city_name (str): Назва міста

    Повертає:
        dict: словник з назвою міста, широтою та довготою
    """

    url = "https://geocoding-api.open-meteo.com/v1/search"
    params = {
        "name": city_name,
        "count": 1,
        "language": "uk",
        "format": "json"
    }

    response = requests.get(url, params=params)
    response.raise_for_status()
    data = response.json()

    if "results" not in data or len(data["results"]) == 0:
        raise ValueError(f"Не вдалося знайти місто: {city_name}")

    result = data["results"][0]

    return {
        "name": result.get("name"),
        "country": result.get("country"),
        "latitude": result.get("latitude"),
        "longitude": result.get("longitude")
    }


# ================================
# БЛОК 3. ЗАВАНТАЖЕННЯ ІСТОРИЧНИХ ДАНИХ З OPEN-METEO
# ================================

def load_historical_weather(latitude, longitude, start_date, end_date, save_csv=True, file_name="weather_daily.csv"):
    """
    Завантажує історичні щоденні метеодані з Open-Meteo.

    Параметри:
        latitude (float): широта
        longitude (float): довгота
        start_date (str): дата початку у форматі YYYY-MM-DD
        end_date (str): дата кінця у форматі YYYY-MM-DD
        save_csv (bool): чи зберігати результат у CSV
        file_name (str): назва CSV-файлу

    Повертає:
        pd.DataFrame: датафрейм з погодними даними
    """

    url = "https://archive-api.open-meteo.com/v1/archive"

    daily_features = [
        "temperature_2m_max",
        "temperature_2m_min",
        "temperature_2m_mean",
        "apparent_temperature_max",
        "apparent_temperature_min",
        "precipitation_sum",
        "rain_sum",
        "snowfall_sum",
        "wind_speed_10m_max",
        "wind_gusts_10m_max"
    ]

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date,
        "end_date": end_date,
        "daily": ",".join(daily_features),
        "timezone": "auto"
    }

    response = requests.get(url, params=params)
    response.raise_for_status()
    data = response.json()

    if "daily" not in data:
        raise ValueError("API не повернуло щоденні дані.")

    df = pd.DataFrame(data["daily"])

    # Перетворюємо дату у datetime
    df["time"] = pd.to_datetime(df["time"])

    # За бажанням зберігаємо у CSV
    if save_csv:
        df.to_csv(file_name, index=False, encoding="utf-8")

    return df


# ================================
# БЛОК 4. ПІДГОТОВКА ДАНИХ ДЛЯ ML
# ================================

def prepare_dataset(df):
    """
    Готує датасет для задачі класифікації опадів.

    Ціль:
        0 - опадів немає
        1 - опади є

    Важливо:
        precipitation_sum використовується тільки для створення target,
        але НЕ використовується як ознака, щоб уникнути витоку даних.

    Повертає:
        X (pd.DataFrame): ознаки
        y (pd.Series): цільова змінна
        prepared_df (pd.DataFrame): датафрейм після підготовки
    """

    prepared_df = df.copy()

    # Формуємо цільову змінну:
    # якщо сума опадів > 0, то 1, інакше 0
    prepared_df["target_precipitation"] = (prepared_df["precipitation_sum"] > 0).astype(int)

    # Додаємо календарні ознаки
    prepared_df["month"] = prepared_df["time"].dt.month
    prepared_df["day_of_year"] = prepared_df["time"].dt.dayofyear
    prepared_df["season"] = prepared_df["month"] % 12 // 3 + 1

    # Створюємо лагові ознаки (інформація за попередній день)
    # Це корисно, бо погода часто має часову залежність
    for col in [
        "temperature_2m_max",
        "temperature_2m_min",
        "temperature_2m_mean",
        "apparent_temperature_max",
        "apparent_temperature_min",
        "wind_speed_10m_max",
        "wind_gusts_10m_max"
    ]:
        prepared_df[f"{col}_lag1"] = prepared_df[col].shift(1)

    # ДОДАТКОВО: лаг для факту опадів попереднього дня
    prepared_df["precipitation_yes_no_lag1"] = prepared_df["target_precipitation"].shift(1)

    # Видаляємо перший рядок, бо після lag там будуть пропуски
    prepared_df = prepared_df.dropna().reset_index(drop=True)

    # Формуємо список ознак
    feature_columns = [
        "temperature_2m_max",
        "temperature_2m_min",
        "temperature_2m_mean",
        "apparent_temperature_max",
        "apparent_temperature_min",
        "wind_speed_10m_max",
        "wind_gusts_10m_max",
        "month",
        "day_of_year",
        "season",
        "temperature_2m_max_lag1",
        "temperature_2m_min_lag1",
        "temperature_2m_mean_lag1",
        "apparent_temperature_max_lag1",
        "apparent_temperature_min_lag1",
        "wind_speed_10m_max_lag1",
        "wind_gusts_10m_max_lag1",
        "precipitation_yes_no_lag1"
    ]

    X = prepared_df[feature_columns]
    y = prepared_df["target_precipitation"]

    return X, y, prepared_df


# ================================
# БЛОК 4. ПІДГОТОВКА ДАНИХ ДЛЯ ML
# ================================

def prepare_dataset(df):
    """
    Готує датасет для задачі класифікації опадів.

    Ціль:
        0 - опадів немає
        1 - опади є

    Важливо:
        precipitation_sum використовується тільки для створення target,
        але НЕ використовується як ознака, щоб уникнути витоку даних.

    Повертає:
        X (pd.DataFrame): ознаки
        y (pd.Series): цільова змінна
        prepared_df (pd.DataFrame): датафрейм після підготовки
    """

    prepared_df = df.copy()

    # Формуємо цільову змінну:
    # якщо сума опадів > 0, то 1, інакше 0
    prepared_df["target_precipitation"] = (prepared_df["precipitation_sum"] > 0).astype(int)

    # Додаємо календарні ознаки
    prepared_df["month"] = prepared_df["time"].dt.month
    prepared_df["day_of_year"] = prepared_df["time"].dt.dayofyear
    prepared_df["season"] = prepared_df["month"] % 12 // 3 + 1

    # Створюємо лагові ознаки (інформація за попередній день)
    # Це корисно, бо погода часто має часову залежність
    for col in [
        "temperature_2m_max",
        "temperature_2m_min",
        "temperature_2m_mean",
        "apparent_temperature_max",
        "apparent_temperature_min",
        "wind_speed_10m_max",
        "wind_gusts_10m_max"
    ]:
        prepared_df[f"{col}_lag1"] = prepared_df[col].shift(1)

    # ДОДАТКОВО: лаг для факту опадів попереднього дня
    prepared_df["precipitation_yes_no_lag1"] = prepared_df["target_precipitation"].shift(1)

    # Видаляємо перший рядок, бо після lag там будуть пропуски
    prepared_df = prepared_df.dropna().reset_index(drop=True)

    # Формуємо список ознак
    feature_columns = [
        "temperature_2m_max",
        "temperature_2m_min",
        "temperature_2m_mean",
        "apparent_temperature_max",
        "apparent_temperature_min",
        "wind_speed_10m_max",
        "wind_gusts_10m_max",
        "month",
        "day_of_year",
        "season",
        "temperature_2m_max_lag1",
        "temperature_2m_min_lag1",
        "temperature_2m_mean_lag1",
        "apparent_temperature_max_lag1",
        "apparent_temperature_min_lag1",
        "wind_speed_10m_max_lag1",
        "wind_gusts_10m_max_lag1",
        "precipitation_yes_no_lag1"
    ]

    X = prepared_df[feature_columns]
    y = prepared_df["target_precipitation"]

    return X, y, prepared_df


# ================================
# БЛОК 5. НАВЧАННЯ ТА ПОРІВНЯННЯ МОДЕЛЕЙ
# ================================

def train_and_evaluate_models(X, y):
    """
    Навчає кілька моделей класифікації, оцінює їх
    і повертає результати та найкращу модель.

    Повертає:
        results_df (pd.DataFrame): таблиця з метриками
        best_model_name (str): назва найкращої моделі
        best_model (sklearn model): навчена модель
        X_test (pd.DataFrame): тестові ознаки
        y_test (pd.Series): тестова ціль
    """

    # Ділимо дані на train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Створюємо словник моделей
    models = {
        "LogisticRegression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(random_state=42, max_iter=1000))
        ]),

        "RandomForest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(
                n_estimators=200,
                max_depth=8,
                random_state=42,
                class_weight="balanced"
            ))
        ])
    }

    results = []
    trained_models = {}

    for model_name, pipeline in models.items():
        # Навчання
        pipeline.fit(X_train, y_train)

        # Прогноз класу
        y_pred = pipeline.predict(X_test)

        # Прогноз ймовірності класу 1
        y_proba = pipeline.predict_proba(X_test)[:, 1]

        # Обчислення метрик
        metrics = {
            "model": model_name,
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "f1_score": f1_score(y_test, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y_test, y_proba)
        }

        results.append(metrics)
        trained_models[model_name] = pipeline

    # Формуємо таблицю результатів
    results_df = pd.DataFrame(results).sort_values(by="f1_score", ascending=False).reset_index(drop=True)

    # Обираємо найкращу модель за F1-score
    best_model_name = results_df.loc[0, "model"]
    best_model = trained_models[best_model_name]

    return results_df, best_model_name, best_model, X_test, y_test


# ================================
# БЛОК 6. ВАЖЛИВІСТЬ ОЗНАК
# ================================

def get_feature_importance(model, feature_names):
    """
    Повертає важливість ознак для RandomForest або LogisticRegression.

    Для RandomForest:
        використовується feature_importances_

    Для LogisticRegression:
        використовується coef_[0]
        abs_importance = абсолютне значення коефіцієнта
        sign = напрям впливу (позитивний або негативний)
    """

    final_model = model.named_steps["model"]

    # -------------------------------
    # Випадок 1. RandomForest
    # -------------------------------
    if hasattr(final_model, "feature_importances_"):
        importance_df = pd.DataFrame({
            "feature": feature_names,
            "importance": final_model.feature_importances_
        })

        importance_df["abs_importance"] = importance_df["importance"].abs()
        importance_df["direction"] = np.where(
            importance_df["importance"] >= 0,
            "positive",
            "negative"
        )

        importance_df = importance_df.sort_values(
            by="abs_importance",
            ascending=False
        ).reset_index(drop=True)

        return importance_df

    # -------------------------------
    # Випадок 2. LogisticRegression
    # -------------------------------
    elif hasattr(final_model, "coef_"):
        coefs = final_model.coef_[0]

        importance_df = pd.DataFrame({
            "feature": feature_names,
            "importance": coefs
        })

        importance_df["abs_importance"] = importance_df["importance"].abs()
        importance_df["direction"] = np.where(
            importance_df["importance"] >= 0,
            "positive",
            "negative"
        )

        importance_df = importance_df.sort_values(
            by="abs_importance",
            ascending=False
        ).reset_index(drop=True)

        return importance_df

    return None


# ================================
# БЛОК 7. ЗАВАНТАЖЕННЯ ПРОГНОЗНИХ ДАНИХ
# ================================

def load_forecast_weather(latitude, longitude, forecast_days=7):
    """
    Завантажує прогнозні щоденні метеодані з Forecast API Open-Meteo.

    Параметри:
        latitude (float): широта
        longitude (float): довгота
        forecast_days (int): кількість днів прогнозу

    Повертає:
        pd.DataFrame: прогнозні щоденні дані
    """

    url = "https://api.open-meteo.com/v1/forecast"

    daily_features = [
        "temperature_2m_max",
        "temperature_2m_min",
        "temperature_2m_mean",
        "apparent_temperature_max",
        "apparent_temperature_min",
        "wind_speed_10m_max",
        "wind_gusts_10m_max"
    ]

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "daily": ",".join(daily_features),
        "timezone": "auto",
        "forecast_days": forecast_days
    }

    response = requests.get(url, params=params)
    response.raise_for_status()
    data = response.json()

    if "daily" not in data:
        raise ValueError("API не повернуло прогнозні дані.")

    forecast_df = pd.DataFrame(data["daily"])
    forecast_df["time"] = pd.to_datetime(forecast_df["time"])

    return forecast_df


# ================================
# БЛОК 8. ПІДГОТОВКА ПРОГНОЗНИХ ОЗНАК
# ================================

def prepare_forecast_features(forecast_df, history_prepared_df):
    """
    Готує ознаки для прогнозу на основі forecast API
    та останнього історичного запису.

    Параметри:
        forecast_df (pd.DataFrame): прогнозні дані
        history_prepared_df (pd.DataFrame): підготовлені історичні дані

    Повертає:
        pd.DataFrame: ознаки для моделі
    """

    future_df = forecast_df.copy()

    # Календарні ознаки
    future_df["month"] = future_df["time"].dt.month
    future_df["day_of_year"] = future_df["time"].dt.dayofyear
    future_df["season"] = future_df["month"] % 12 // 3 + 1

    # Беремо останній історичний запис
    last_row = history_prepared_df.iloc[-1]

    # Створюємо лагові ознаки для кожного прогнозного дня
    future_df["temperature_2m_max_lag1"] = last_row["temperature_2m_max"]
    future_df["temperature_2m_min_lag1"] = last_row["temperature_2m_min"]
    future_df["temperature_2m_mean_lag1"] = last_row["temperature_2m_mean"]
    future_df["apparent_temperature_max_lag1"] = last_row["apparent_temperature_max"]
    future_df["apparent_temperature_min_lag1"] = last_row["apparent_temperature_min"]
    future_df["wind_speed_10m_max_lag1"] = last_row["wind_speed_10m_max"]
    future_df["wind_gusts_10m_max_lag1"] = last_row["wind_gusts_10m_max"]
    future_df["precipitation_yes_no_lag1"] = last_row["target_precipitation"]

    # Той самий список ознак, що і під час навчання
    feature_columns = [
        "temperature_2m_max",
        "temperature_2m_min",
        "temperature_2m_mean",
        "apparent_temperature_max",
        "apparent_temperature_min",
        "wind_speed_10m_max",
        "wind_gusts_10m_max",
        "month",
        "day_of_year",
        "season",
        "temperature_2m_max_lag1",
        "temperature_2m_min_lag1",
        "temperature_2m_mean_lag1",
        "apparent_temperature_max_lag1",
        "apparent_temperature_min_lag1",
        "wind_speed_10m_max_lag1",
        "wind_gusts_10m_max_lag1",
        "precipitation_yes_no_lag1"
    ]

    X_future = future_df[feature_columns]

    return X_future, future_df


# ================================
# БЛОК 8. ПІДГОТОВКА ПРОГНОЗНИХ ОЗНАК
# ================================

def prepare_forecast_features(forecast_df, history_prepared_df):
    """
    Готує ознаки для прогнозу на основі forecast API
    та останнього історичного запису.

    Параметри:
        forecast_df (pd.DataFrame): прогнозні дані
        history_prepared_df (pd.DataFrame): підготовлені історичні дані

    Повертає:
        pd.DataFrame: ознаки для моделі
    """

    future_df = forecast_df.copy()

    # Календарні ознаки
    future_df["month"] = future_df["time"].dt.month
    future_df["day_of_year"] = future_df["time"].dt.dayofyear
    future_df["season"] = future_df["month"] % 12 // 3 + 1

    # Беремо останній історичний запис
    last_row = history_prepared_df.iloc[-1]

    # Створюємо лагові ознаки для кожного прогнозного дня
    future_df["temperature_2m_max_lag1"] = last_row["temperature_2m_max"]
    future_df["temperature_2m_min_lag1"] = last_row["temperature_2m_min"]
    future_df["temperature_2m_mean_lag1"] = last_row["temperature_2m_mean"]
    future_df["apparent_temperature_max_lag1"] = last_row["apparent_temperature_max"]
    future_df["apparent_temperature_min_lag1"] = last_row["apparent_temperature_min"]
    future_df["wind_speed_10m_max_lag1"] = last_row["wind_speed_10m_max"]
    future_df["wind_gusts_10m_max_lag1"] = last_row["wind_gusts_10m_max"]
    future_df["precipitation_yes_no_lag1"] = last_row["target_precipitation"]

    # Той самий список ознак, що і під час навчання
    feature_columns = [
        "temperature_2m_max",
        "temperature_2m_min",
        "temperature_2m_mean",
        "apparent_temperature_max",
        "apparent_temperature_min",
        "wind_speed_10m_max",
        "wind_gusts_10m_max",
        "month",
        "day_of_year",
        "season",
        "temperature_2m_max_lag1",
        "temperature_2m_min_lag1",
        "temperature_2m_mean_lag1",
        "apparent_temperature_max_lag1",
        "apparent_temperature_min_lag1",
        "wind_speed_10m_max_lag1",
        "wind_gusts_10m_max_lag1",
        "precipitation_yes_no_lag1"
    ]

    X_future = future_df[feature_columns]

    return X_future, future_df


# ================================
# БЛОК 9. ПРОГНОЗ ОПАДІВ
# ================================

def make_forecast(best_model, X_future, future_df):
    """
    Робить прогноз опадів для майбутніх днів.

    Повертає:
        pd.DataFrame: таблиця з результатами прогнозу
    """

    predicted_class = best_model.predict(X_future)
    predicted_proba = best_model.predict_proba(X_future)[:, 1]

    result_df = future_df[[
        "time",
        "temperature_2m_max",
        "temperature_2m_min",
        "temperature_2m_mean",
        "wind_speed_10m_max"
    ]].copy()

    result_df["precipitation_prediction"] = predicted_class
    result_df["probability_of_precipitation"] = predicted_proba

    # Текстовий зрозумілий результат
    result_df["forecast_text"] = result_df["precipitation_prediction"].map({
        0: "Опадів не очікується",
        1: "Очікуються опади"
    })

    return result_df
