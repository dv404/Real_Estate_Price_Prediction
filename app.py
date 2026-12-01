"""
app.py
------
Streamlit web application for the NY House Price Prediction project.
Provides an interactive price estimator and rich data visualizations.
"""

import sys
from pathlib import Path

# Ensure src/ is on the path so we can import our modules
SRC_DIR = Path(__file__).resolve().parent / "src"
sys.path.insert(0, str(SRC_DIR))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from predict import predict_price
from data_preprocessing import load_raw_data, clean_data

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NY House Price Predictor",
    page_icon="🏙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Custom CSS — dark premium theme
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;900&display=swap');

  html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
  }

  /* Main background */
  .stApp {
    background: linear-gradient(135deg, #0f0f1a 0%, #1a1a2e 50%, #16213e 100%);
    color: #e0e6f0;
  }

  /* Sidebar */
  section[data-testid="stSidebar"] {
    background: rgba(255,255,255,0.04);
    backdrop-filter: blur(20px);
    border-right: 1px solid rgba(255,255,255,0.08);
  }

  /* Metric cards */
  [data-testid="stMetric"] {
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 16px;
    padding: 1rem 1.5rem;
    backdrop-filter: blur(10px);
  }

  [data-testid="stMetricValue"] {
    font-size: 2rem !important;
    font-weight: 700 !important;
    background: linear-gradient(90deg, #7c3aed, #2563eb);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
  }

  /* Hero banner */
  .hero-banner {
    background: linear-gradient(135deg, rgba(124,58,237,0.25) 0%, rgba(37,99,235,0.25) 100%);
    border: 1px solid rgba(124,58,237,0.3);
    border-radius: 24px;
    padding: 2.5rem 3rem;
    margin-bottom: 2rem;
    text-align: center;
  }

  .hero-title {
    font-size: 3rem;
    font-weight: 900;
    background: linear-gradient(90deg, #a78bfa, #60a5fa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.5rem;
  }

  .hero-sub {
    font-size: 1.1rem;
    color: rgba(224,230,240,0.7);
    font-weight: 300;
  }

  /* Price result card */
  .price-card {
    background: linear-gradient(135deg, rgba(124,58,237,0.3), rgba(37,99,235,0.3));
    border: 1px solid rgba(124,58,237,0.5);
    border-radius: 20px;
    padding: 2rem;
    text-align: center;
    margin-top: 1.5rem;
  }

  .price-amount {
    font-size: 3.5rem;
    font-weight: 900;
    background: linear-gradient(90deg, #a78bfa, #60a5fa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
  }

  .price-label {
    font-size: 1rem;
    color: rgba(224,230,240,0.6);
    margin-bottom: 0.5rem;
  }

  /* Section headers */
  .section-title {
    font-size: 1.5rem;
    font-weight: 700;
    color: #a78bfa;
    margin: 2rem 0 1rem;
    border-bottom: 1px solid rgba(167,139,250,0.2);
    padding-bottom: 0.5rem;
  }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Cached data loader
# ─────────────────────────────────────────────────────────────────────────────
DATA_PATH = Path(__file__).resolve().parent / "NY-House-Dataset.csv"

@st.cache_data(show_spinner=False)
def get_clean_data():
    raw = load_raw_data(DATA_PATH)
    return clean_data(raw)

# ─────────────────────────────────────────────────────────────────────────────
# Hero Section
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-banner">
  <div class="hero-title">🏙️ NY House Price Predictor</div>
  <div class="hero-sub">Machine-learning powered property valuation for New York City &amp; surroundings</div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Sidebar — Prediction inputs
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏠 Property Details")
    st.markdown("Fill in the details below to get an instant price estimate.")

    beds = st.slider("🛏️ Bedrooms", min_value=0, max_value=10, value=2, step=1)
    bath = st.slider("🚿 Bathrooms", min_value=0, max_value=10, value=2, step=1)
    propertysqft = st.number_input(
        "📐 Property Size (sq ft)", min_value=100, max_value=20000, value=1400, step=50
    )

    st.markdown("---")
    st.markdown("### 📍 Location (NYC Defaults)")
    latitude  = st.number_input("Latitude",  value=40.7614, format="%.4f", step=0.001)
    longitude = st.number_input("Longitude", value=-73.9745, format="%.4f", step=0.001)

    st.markdown("---")
    predict_btn = st.button("🔮 Predict Price", width="stretch", type="primary")

# ─────────────────────────────────────────────────────────────────────────────
# Prediction output
# ─────────────────────────────────────────────────────────────────────────────
if predict_btn:
    try:
        price = predict_price(latitude, longitude, beds, bath, propertysqft)
        st.markdown(f"""
        <div class="price-card">
          <div class="price-label">Estimated Market Value</div>
          <div class="price-amount">${price:,.0f}</div>
          <div class="price-label" style="margin-top:0.5rem">
            Based on {beds} bed · {bath} bath · {propertysqft:,} sq ft @ ({latitude:.4f}, {longitude:.4f})
          </div>
        </div>
        """, unsafe_allow_html=True)
    except FileNotFoundError:
        st.error("⚠️ Model not found. Please run `python src/train.py` first to train and save the model.")
    except Exception as e:
        st.error(f"Prediction error: {e}")

# ─────────────────────────────────────────────────────────────────────────────
# Data loading with spinner
# ─────────────────────────────────────────────────────────────────────────────
with st.spinner("Loading and cleaning dataset..."):
    try:
        df = get_clean_data()
        data_loaded = True
    except Exception as e:
        st.error(f"Could not load data: {e}")
        data_loaded = False

# ─────────────────────────────────────────────────────────────────────────────
# Dashboard KPIs
# ─────────────────────────────────────────────────────────────────────────────
if data_loaded:
    st.markdown('<div class="section-title">📊 Dataset Overview</div>', unsafe_allow_html=True)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Listings",   f"{len(df):,}")
    c2.metric("Median Price",     f"${df['PRICE'].median():,.0f}")
    c3.metric("Avg Beds",         f"{df['BEDS'].mean():.1f}")
    c4.metric("Avg Baths",        f"{df['BATH'].mean():.1f}")
    c5.metric("Avg Size (sq ft)", f"{df['PROPERTYSQFT'].mean():,.0f}")

    # ── Tabs for visualizations ────────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs(
        ["📈 Price Distribution", "🗺️ Geo Map", "🔍 Feature Correlations", "📋 Raw Data"]
    )

    PLOTLY_LAYOUT = dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.03)",
        font_color="#e0e6f0",
        font_family="Inter",
    )

    # Tab 1: Price Distribution
    with tab1:
        col1, col2 = st.columns(2)

        with col1:
            fig_hist = px.histogram(
                df, x="PRICE", nbins=60,
                title="Property Price Distribution",
                color_discrete_sequence=["#7c3aed"],
            )
            fig_hist.update_layout(**PLOTLY_LAYOUT)
            st.plotly_chart(fig_hist, width="stretch")

        with col2:
            fig_box = px.box(
                df, x="BEDS", y="PRICE",
                title="Price Spread by Bedrooms",
                color_discrete_sequence=["#2563eb"],
            )
            fig_box.update_layout(**PLOTLY_LAYOUT)
            st.plotly_chart(fig_box, width="stretch")

        fig_scatter = px.scatter(
            df, x="PROPERTYSQFT", y="PRICE",
            title="Price vs. Property Size",
            color="BEDS",
            color_continuous_scale="Viridis",
            labels={"PROPERTYSQFT": "Property Size (sq ft)", "PRICE": "Price (USD)"},
            opacity=0.6,
        )
        fig_scatter.update_layout(**PLOTLY_LAYOUT)
        st.plotly_chart(fig_scatter, width="stretch")

    # Tab 2: Geo Map
    with tab2:
        df_map = df.dropna(subset=["LATITUDE", "LONGITUDE"])
        fig_map = px.density_map(
            df_map,
            lat="LATITUDE", lon="LONGITUDE", z="PRICE",
            radius=12,
            center=dict(lat=df_map["LATITUDE"].mean(), lon=df_map["LONGITUDE"].mean()),
            zoom=9,
            map_style="open-street-map",
            color_continuous_scale="Plasma",
            title="Property Price Heatmap — New York",
        )
        fig_map.update_layout(**PLOTLY_LAYOUT, margin={"r": 0, "t": 40, "l": 0, "b": 0})
        st.plotly_chart(fig_map, width="stretch")

    # Tab 3: Correlations
    with tab3:
        corr_cols = ["PRICE", "BEDS", "BATH", "PROPERTYSQFT", "LATITUDE", "LONGITUDE"]
        corr = df[corr_cols].corr()

        fig_corr = px.imshow(
            corr,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            title="Feature Correlation Heatmap",
            aspect="auto",
        )
        fig_corr.update_layout(**PLOTLY_LAYOUT)
        st.plotly_chart(fig_corr, width="stretch")

        col1, col2 = st.columns(2)
        with col1:
            avg_beds = df.groupby("BEDS")["PRICE"].median().reset_index()
            fig_beds = px.bar(
                avg_beds, x="BEDS", y="PRICE",
                title="Median Price by Bedrooms",
                color_discrete_sequence=["#7c3aed"],
            )
            fig_beds.update_layout(**PLOTLY_LAYOUT)
            st.plotly_chart(fig_beds, width="stretch")

        with col2:
            avg_bath = df.groupby("BATH")["PRICE"].median().reset_index()
            fig_bath = px.bar(
                avg_bath, x="BATH", y="PRICE",
                title="Median Price by Bathrooms",
                color_discrete_sequence=["#2563eb"],
            )
            fig_bath.update_layout(**PLOTLY_LAYOUT)
            st.plotly_chart(fig_bath, width="stretch")

    # Tab 4: Raw Data
    with tab4:
        st.markdown(f"Showing cleaned dataset ({len(df):,} rows)")
        st.dataframe(df.head(500), width="stretch")
        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Download Cleaned CSV", csv, "ny_house_cleaned.csv", "text/csv")
