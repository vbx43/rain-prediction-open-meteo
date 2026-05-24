# ================================
# БЛОК 12. STREAMLIT APP (app.py)
# ================================

import streamlit as st
import pandas as pd

from utils import (
    get_coordinates_by_city,
    load_historical_weather,
    prepare_dataset,
    train_and_evaluate_models,
    get_feature_importance,
    load_forecast_weather,
    prepare_forecast_features,
    make_forecast
)


st.set_page_config(page_title="Прогноз опадів", layout="wide")

st.title("Прогноз опадів на основі Open-Meteo")
st.write("Міні-сервіс для завантаження погодних даних, навчання ML-моделі та прогнозу опадів.")

# -------------------------------
# Блок 1. Введення параметрів
# -------------------------------
st.header("1. Завантаження даних")

city_name = st.text_input("Введіть назву міста", value="Kyiv")

col1, col2 = st.columns(2)
with col1:
    start_date = st.date_input("Дата початку", value=pd.to_datetime("2022-01-01"))
with col2:
    end_date = st.date_input("Дата кінця", value=pd.to_datetime("2025-12-31"))

if st.button("Завантажити історичні дані"):
    try:
        city_info = get_coordinates_by_city(city_name)

        df_weather = load_historical_weather(
            latitude=city_info["latitude"],
            longitude=city_info["longitude"],
            start_date=str(start_date),
            end_date=str(end_date),
            save_csv=True,
            file_name="weather_daily.csv"
        )

        st.session_state["city_info"] = city_info
        st.session_state["df_weather"] = df_weather

        st.success(f"Дані для {city_info['name']}, {city_info['country']} успішно завантажено.")
        st.dataframe(df_weather.head())

    except Exception as e:
        st.error(f"Помилка під час завантаження даних: {e}")

# -------------------------------
# Блок 2. Навчання моделі
# -------------------------------
st.header("2. Навчання моделей")

if "df_weather" in st.session_state:
    if st.button("Навчити моделі"):
        try:
            # Беремо історичні дані із session_state
            df_weather = st.session_state["df_weather"]

            # Готуємо ознаки та цільову змінну
            X, y, prepared_df = prepare_dataset(df_weather)

            # Навчаємо моделі та отримуємо результати
            results_df, best_model_name, best_model, X_test, y_test = train_and_evaluate_models(X, y)

            # Зберігаємо все необхідне для наступних блоків
            st.session_state["prepared_df"] = prepared_df
            st.session_state["best_model"] = best_model
            st.session_state["best_model_name"] = best_model_name
            st.session_state["results_df"] = results_df
            st.session_state["feature_columns"] = X.columns.tolist()

            # Повідомлення про завершення навчання
            st.success(f"Навчання завершено. Найкраща модель: {best_model_name}")

            # -------------------------------
            # Таблиця результатів усіх моделей
            # -------------------------------
            st.subheader("Порівняння моделей")
            st.dataframe(results_df.round(3))

            # -------------------------------
            # Метрики фінальної моделі
            # -------------------------------
            best_row = results_df.iloc[0]

            st.subheader("Метрики фінальної моделі")

            col1, col2, col3 = st.columns(3)
            col1.metric("Accuracy", f"{best_row['accuracy']:.3f}")
            col2.metric("Precision", f"{best_row['precision']:.3f}")
            col3.metric("Recall", f"{best_row['recall']:.3f}")

            col4, col5 = st.columns(2)
            col4.metric("F1-score", f"{best_row['f1_score']:.3f}")
            col5.metric("ROC-AUC", f"{best_row['roc_auc']:.3f}")

            # -------------------------------
            # Візуалізація метрик фінальної моделі
            # -------------------------------
            st.subheader("Візуалізація метрик")

            metrics_df = pd.DataFrame({
                "metric": ["accuracy", "precision", "recall", "f1_score", "roc_auc"],
                "value": [
                    best_row["accuracy"],
                    best_row["precision"],
                    best_row["recall"],
                    best_row["f1_score"],
                    best_row["roc_auc"]
                ]
            })

            st.bar_chart(metrics_df.set_index("metric"))

            # -------------------------------
            # Важливість ознак
            # -------------------------------
            importance_df = get_feature_importance(best_model, X.columns)

            if importance_df is not None and not importance_df.empty:
                st.subheader("Важливість ознак фінальної моделі")

                # Показуємо таблицю важливості ознак
                st.dataframe(importance_df.round(4))

                # Для універсального графіка беремо абсолютну важливість
                chart_df = importance_df.head(10)[["feature", "abs_importance"]].copy()
                chart_df = chart_df.set_index("feature")

                st.subheader("Топ-10 ознак за важливістю")
                st.bar_chart(chart_df)

                # Додаткове пояснення для Logistic Regression
                if best_model_name == "LogisticRegression":
                    st.info(
                        "Для Logistic Regression важливість ознак обчислена "
                        "на основі абсолютних значень коефіцієнтів моделі. "
                        "Стовпець 'direction' показує напрям впливу ознаки "
                        "на ймовірність класу 'є опади'."
                    )

                    st.subheader("Напрям впливу ознак")
                    st.dataframe(
                        importance_df[["feature", "importance", "direction"]]
                        .head(10)
                        .round(4)
                    )

                # Додаткове пояснення для RandomForest
                elif best_model_name == "RandomForest":
                    st.info(
                        "Для Random Forest важливість ознак показує, "
                        "наскільки сильно кожна ознака впливає на рішення моделі."
                    )

            else:
                st.info("Для цієї моделі важливість ознак недоступна.")

        except Exception as e:
            st.error(f"Помилка під час навчання моделі: {e}")
else:
    st.info("Спочатку потрібно завантажити історичні дані.")

# -------------------------------
# Блок 3. Прогноз
# -------------------------------
st.header("3. Прогноз опадів")

forecast_days = st.slider("Кількість днів прогнозу", min_value=1, max_value=14, value=7)

if "best_model" in st.session_state and "city_info" in st.session_state and "prepared_df" in st.session_state:
    if st.button("Зробити прогноз"):
        try:
            city_info = st.session_state["city_info"]
            best_model = st.session_state["best_model"]
            prepared_df = st.session_state["prepared_df"]

            forecast_df = load_forecast_weather(
                latitude=city_info["latitude"],
                longitude=city_info["longitude"],
                forecast_days=forecast_days
            )

            X_future, future_df = prepare_forecast_features(forecast_df, prepared_df)
            forecast_result = make_forecast(best_model, X_future, future_df)

            st.success("Прогноз успішно побудовано.")
            st.dataframe(forecast_result)

            # Зручний текстовий вивід для користувача
            st.subheader("Результат прогнозу")
            for _, row in forecast_result.iterrows():
                st.write(
                    f"**{row['time'].date()}**: {row['forecast_text']} "
                    f"(ймовірність: {row['probability_of_precipitation']:.2%})"
                )

        except Exception as e:
            st.error(f"Помилка під час прогнозування: {e}")
else:
    st.info("Спочатку завантажте дані та навчіть модель.")

