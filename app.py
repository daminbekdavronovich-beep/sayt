import streamlit as st
import pandas as pd
import numpy as np
import pydeck as pdk
import plotly.express as px
from sklearn.cluster import KMeans

st.set_page_config(page_title="Enterprise Multi-Bank Analytics", layout="wide")

st.title("🏦 Enterprise Multi-Bank Filial Analitika Platformasi")

# =====================
# FILE UPLOAD
# =====================
filial_file = st.file_uploader("Filial dataset (CSV/XLSX)", type=["csv","xlsx"])
stat_file = st.file_uploader("Hudud statistik dataset (CSV/XLSX)", type=["csv","xlsx"])

def read_file(file):
    if file.name.endswith(".csv"):
        df = pd.read_csv(file)
    else:
        df = pd.read_excel(file)
    return df

if filial_file and stat_file:

    filial_df = read_file(filial_file)
    stat_df = read_file(stat_file)

    # Column cleaning
    filial_df.columns = filial_df.columns.str.strip().str.lower()
    stat_df.columns = stat_df.columns.str.strip().str.lower()

    required_filial = {"bank","viloyat","tuman","lat","lon"}
    required_stat = {"viloyat","tuman","aholi","savdo_hajmi","lat","lon"}

    if not required_filial.issubset(filial_df.columns):
        st.error("Filial dataset ustunlari noto‘g‘ri")
        st.write(filial_df.columns)
        st.stop()

    if not required_stat.issubset(stat_df.columns):
        st.error("Statistika dataset ustunlari noto‘g‘ri")
        st.write(stat_df.columns)
        st.stop()

    # =====================
    # BANK TANLASH
    # =====================
    banklar = filial_df["bank"].unique()
    tanlangan_bank = st.sidebar.selectbox("Bank tanlang", banklar)

    filial_filtered = filial_df[filial_df["bank"] == tanlangan_bank]

    # Filial soni
    filial_count = (
        filial_filtered
        .groupby(["viloyat","tuman"])
        .size()
        .reset_index(name="filial_soni")
    )

    df = pd.merge(stat_df, filial_count,
                  on=["viloyat","tuman"],
                  how="left")

    df["filial_soni"] = df["filial_soni"].fillna(0)

    # =====================
    # TALAB FORMULA
    # =====================
    df["talab_index"] = (
        df["aholi"] * 0.5 +
        df["savdo_hajmi"] * 0.3 -
        df["filial_soni"] * 150000
    )

    # =====================
    # AI CLUSTERING
    # =====================
    X = df[["aholi","savdo_hajmi"]]

    if len(df) >= 3:
        kmeans = KMeans(n_clusters=3, n_init=10)
        df["cluster"] = kmeans.fit_predict(X)
    else:
        df["cluster"] = 0

    # Radius normalization
    if df["talab_index"].max() != df["talab_index"].min():
        df["radius"] = (
            (df["talab_index"] - df["talab_index"].min()) /
            (df["talab_index"].max() - df["talab_index"].min())
        ) * 6000 + 1000
    else:
        df["radius"] = 3000

    # =====================
    # METRICS
    # =====================
    col1, col2, col3 = st.columns(3)

    col1.metric("Jami filial", len(filial_filtered))
    col2.metric("Hududlar", len(df))
    col3.metric("Optimal hudud",
                df.loc[df["talab_index"].idxmax()]["tuman"])

    # =====================
    # MAP
    # =====================
    filial_layer = pdk.Layer(
        "ScatterplotLayer",
        filial_filtered,
        get_position='[lon, lat]',
        get_radius=4000,
        get_fill_color=[200,0,0],
        pickable=True
    )

    talab_layer = pdk.Layer(
        "ScatterplotLayer",
        df,
        get_position='[lon, lat]',
        get_radius="radius",
        get_fill_color=["cluster*80", 50, 200],
        pickable=True
    )

    view = pdk.ViewState(
        latitude=df["lat"].mean(),
        longitude=df["lon"].mean(),
        zoom=6
    )

    st.subheader("🗺 Filiallar va Talab Klasterlari")

    st.pydeck_chart(pdk.Deck(
        layers=[filial_layer, talab_layer],
        initial_view_state=view,
        tooltip={"text":"{tuman}\nTalab: {talab_index}\nCluster: {cluster}"}
    ))

    # =====================
    # ROI MODEL
    # =====================
    st.subheader("💰 ROI Investor Hisobi")

    invest = st.slider("Investitsiya ($)",200000,2000000,500000)
    daromad = st.slider("Yillik daromad ($)",300000,3000000,1200000)

    roi = (daromad - invest) / invest * 100
    st.metric("ROI (%)", round(roi,2))

    # =====================
    # GRAFIK
    # =====================
    st.subheader("📊 Talab Tahlili")

    fig = px.scatter(
        df,
        x="aholi",
        y="savdo_hajmi",
        color="cluster",
        size="radius",
        hover_name="tuman"
    )

    st.plotly_chart(fig, use_container_width=True)

else:
    st.info("Filial va Statistika datasetlarini yuklang.")