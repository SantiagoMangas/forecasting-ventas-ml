import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(page_title="ForecastingVentas", layout="centered")

st.title("Forecasting Ventas - Demo")

st.write("Sube un CSV con columnas de fecha y ventas para ver un ejemplo.")

uploaded = st.file_uploader("Archivo CSV", type=["csv"])

if uploaded is not None:
    df = pd.read_csv(uploaded, parse_dates=True)
    st.write(df.head())
    st.line_chart(df.select_dtypes(include=["number"]))
else:
    st.info("No hay archivo cargado. Usa el ejemplo de la carpeta `data/raw`.")
