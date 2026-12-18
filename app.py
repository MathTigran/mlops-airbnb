"""ДЗ2: streamlit run app.py — анализ CSV без S3, модели и API."""
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src.monitoring import clean_predictions, describe_predictions, histogram_data, quantile_data

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Airbnb · Анализ прогнозов", page_icon="🏠", layout="wide")
st.title("Анализ прогнозов стоимости жилья")
st.caption("Загрузите результаты инференса и сравните базовую и новую выборки. Цены показаны в единицах исходных данных.")

source = st.radio("Источник данных", ["Демонстрационные CSV", "Загрузить свои CSV"], horizontal=True)
samples = {}
raw_counts = {}


def add_sample(raw, name, key):
    if raw.empty:
        st.error(f"{name}: файл не содержит строк.")
        return
    columns = raw.columns.tolist()
    default = columns.index("prediction") if "prediction" in columns else 0
    selected = st.selectbox(f"{name}: колонка с прогнозом", columns, index=default, key=key)
    try:
        cleaned, dropped = clean_predictions(raw, selected)
    except ValueError as exc:
        st.error(f"{name}: {exc}")
        return
    samples[name] = cleaned
    raw_counts[name] = len(raw)
    if dropped:
        st.warning(f"{name}: исключено {dropped} из {len(raw)} строк — пропуски, нечисловые, бесконечные или отрицательные прогнозы.")


if source == "Демонстрационные CSV":
    st.info("Демо: две синтетические выборки, созданные с seed=42. Прогнозы и y_true искусственные; они не описывают качество реальной модели или изменение рынка.")
    for name, filename in [("Базовая", "baseline_predictions.csv"), ("Новая", "new_predictions.csv")]:
        path = ROOT / "examples" / filename
        add_sample(pd.read_csv(path), name, f"column_{name}")
        st.download_button(f"Скачать CSV: {name.lower()}", path.read_bytes(), file_name=filename, mime="text/csv")
else:
    st.caption("CSV с заголовком и разделителем-запятой, UTF-8. Колонка prediction или выбранный вами столбец; y_true необязательна. До 10 МБ на файл.")
    for name in ("Базовая", "Новая"):
        uploaded = st.file_uploader(f"{name} выборка", type=["csv"], key=f"upload_{name}", max_upload_size=10)
        if uploaded is not None:
            try:
                raw = pd.read_csv(uploaded)
            except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
                st.error(f"{name}: не удалось прочитать CSV ({type(exc).__name__}). Проверьте формат и кодировку.")
            else:
                add_sample(raw, name, f"column_{name}")

if not samples:
    st.info("Добавьте хотя бы один CSV с прогнозами, чтобы увидеть статистику и графики.")
    st.stop()

st.subheader("Сводные показатели")
for column, (name, frame) in zip(st.columns(len(samples)), samples.items()):
    with column:
        st.markdown(f"**{name} выборка**")
        st.metric("Объектов", len(frame))
        st.metric("Средний прогноз", f"{frame['prediction'].mean():,.2f}")
        st.metric("Медианный прогноз", f"{frame['prediction'].median():,.2f}")
        st.caption(f"Прочитано строк: {raw_counts[name]}; принято: {len(frame)}.")
summary = pd.DataFrame({name: describe_predictions(frame) for name, frame in samples.items()}).T
st.dataframe(summary, width="stretch")
if len(samples) == 2:
    difference = samples["Новая"]["prediction"].mean() - samples["Базовая"]["prediction"].mean()
    st.write(f"Разница среднего прогноза (новая − базовая): {difference:+,.2f}.")
    st.caption("Сравнение описательное. Различие распределений само по себе не означает ухудшение качества модели.")
else:
    st.info("Добавьте второй CSV для сравнения базовой и новой выборок.")

bins = st.slider("Количество интервалов гистограммы", 10, 60, 30, step=5)
histogram = histogram_data(samples, bins)
chart = alt.Chart(histogram).mark_bar(opacity=0.45).encode(
    x=alt.X("От:Q", title="Прогноз цены", bin="binned"), x2="До:Q",
    y=alt.Y("Доля, %:Q", stack=None), color="Выборка:N",
    tooltip=["Выборка:N", "От:Q", "До:Q", "Объектов:Q", alt.Tooltip("Доля, %:Q", format=".2f")],
).properties(title="Распределение прогнозов", height=320)
st.altair_chart(chart, width="stretch")
st.caption("У обеих выборок одинаковые интервалы. Доли нормированы отдельно, поэтому сравнение не зависит от числа строк.")

quantiles = alt.Chart(quantile_data(samples)).mark_line().encode(
    x=alt.X("Процентиль:Q", scale=alt.Scale(domain=[0, 100])),
    y=alt.Y("Прогноз:Q", title="Прогноз цены"), color="Выборка:N",
    tooltip=["Выборка:N", "Процентиль:Q", alt.Tooltip("Прогноз:Q", format=".2f")],
).properties(title="Квантили прогнозов", height=320)
st.altair_chart(quantiles, width="stretch")
st.caption("50-й процентиль — медиана, 90-й — значение, ниже которого находится около 90% прогнозов.")

quality = []
for name, frame in samples.items():
    if "y_true" in frame:
        valid = np.isfinite(frame["y_true"]) & (frame["y_true"] >= 0)
        if valid.any():
            error = frame.loc[valid, "prediction"] - frame.loc[valid, "y_true"]
            quality.append({"Выборка": name, "Строк с истинной ценой": int(valid.sum()),
                            "MAE": float(error.abs().mean()), "RMSE": float(np.sqrt((error ** 2).mean()))})
if quality:
    st.subheader("Качество на строках с y_true")
    st.dataframe(pd.DataFrame(quality), hide_index=True, width="stretch")

with st.expander("Первые 20 принятых строк"):
    for name, frame in samples.items():
        st.write(name)
        st.dataframe(frame.head(20), hide_index=True, width="stretch")
