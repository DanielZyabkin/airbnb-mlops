from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


def prices(file):
    table = pd.read_csv(file)
    if "prediction" not in table:
        raise ValueError("Нужна колонка prediction")
    values = pd.to_numeric(table.prediction, errors="coerce")
    if values.empty or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Укажите хотя бы одну цену. Все цены должны быть конечными и неотрицательными.")
    return values


st.set_page_config(page_title="Ночь в Лондоне", layout="wide")
st.title("Ночь в Лондоне")
st.caption("Прогнозы в GBP за ночь · одна строка на объявление")
budget = st.sidebar.number_input("Бюджет за ночь, £", min_value=0, value=150, step=10)
demo = st.sidebar.checkbox("Синтетический пример", value=True)
labels = ["Базовая", "Новая"]
samples = {}
for col, label, month in zip(st.columns(2), labels, ["june", "september"]):
    with col:
        st.subheader(label)
        if demo:
            file = Path(__file__).parent / "examples" / f"{month}.csv"
        else:
            file = st.file_uploader("CSV с колонкой prediction", type="csv", key=month)
        if file is None:
            continue
        try:
            values = prices(file)
        except (ValueError, pd.errors.ParserError) as error:
            st.error(str(error))
            continue
        samples[label] = values
        st.metric("В пределах бюджета", f"{values.le(budget).mean():.1%}")
        st.write(f"Объявлений: {len(values):,} · Медиана £{values.median():.2f} · "
                 f"Среднее £{values.mean():.2f} · P90 £{values.quantile(.9):.2f}")

if not samples:
    st.info("Выберите CSV или включите пример.")
    st.stop()

if len(samples) == 2:
    base, current = samples.values()
    change = 100 * (current.le(budget).mean() - base.le(budget).mean())
    st.write(f"Изменение доли доступных вариантов: {change:+.1f} п. п.")

st.subheader("Как распределены цены")
edges = [0, 50, 100, 150, 200, 300, 500, 1000, np.inf]
bands = ["<50", "50–99", "100–149", "150–199", "200–299", "300–499", "500–999", "≥1000"]
shares = {key: np.histogram(series, bins=edges)[0] * 100 / len(series)
          for key, series in samples.items()}
st.bar_chart(pd.DataFrame(shares, index=bands), stack=False,
             x_label="Цена, £ (целая часть)", y_label="Доля объявлений, %")

st.subheader("Какой бюджет нужен для выбранной доли объявлений")
percentiles = np.arange(1, 100)
curves = {key: series.quantile(percentiles / 100).to_numpy()
          for key, series in samples.items()}
st.line_chart(pd.DataFrame(curves, index=percentiles),
              x_label="Доля вариантов в пределах бюджета, %", y_label="Бюджет, £")
st.caption("Изменение прогнозов может отражать состав жилья. Для оценки ошибки нужны фактические цены.")
