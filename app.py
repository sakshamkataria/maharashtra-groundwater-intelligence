from __future__ import annotations

from pathlib import Path
import math

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


# -----------------------------------------------------------------------------
# Paths and page setup
# -----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Maharashtra_Groundwater_Cleaned_1996_2020.csv"
MODEL_PATH = BASE_DIR / "models" / "groundwater_rf_model.joblib"

st.set_page_config(
    page_title="Maharashtra Groundwater Intelligence",
    page_icon="💧",
    layout="wide",
)

# High-contrast KPI cards: explicit dark text on a light background.
st.markdown(
    """
    <style>
      .block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
      .app-subtitle {color: #334155; font-size: 1rem; margin-top: -0.45rem;}
      .kpi-card {
        background: #F1F5F9;
        border: 1px solid #CBD5E1;
        border-left: 5px solid #0F766E;
        border-radius: 12px;
        padding: 16px 18px;
        min-height: 112px;
      }
      .kpi-label {
        color: #334155 !important;
        font-size: 0.92rem;
        font-weight: 700;
        margin-bottom: 9px;
      }
      .kpi-value {
        color: #0F172A !important;
        font-size: 1.85rem;
        line-height: 1.15;
        font-weight: 800;
      }
      .section-note {color: #334155; font-size: 0.92rem;}
      div.stButton > button[kind="primaryFormSubmit"] {
        background: #0F766E;
        border: 1px solid #0F766E;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Load data and model
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading groundwater observations...")
def load_data(path: str) -> pd.DataFrame:
    data = pd.read_csv(path, low_memory=False)

    # Support the cleaned project CSV and, if needed, the original CGWB names.
    data = data.rename(
        columns={
            "Data Acquisition Time": "observation_datetime",
            "Groundwater Level Quarterly Manual (meter)": "gwl_m_bgl",
        }
    )

    required = [
        "Station", "District", "Latitude", "Longitude",
        "observation_datetime", "gwl_m_bgl"
    ]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")

    data["observation_datetime"] = pd.to_datetime(
        data["observation_datetime"], errors="coerce", dayfirst=True
    )
    data["gwl_m_bgl"] = pd.to_numeric(data["gwl_m_bgl"], errors="coerce")
    data["Latitude"] = pd.to_numeric(data["Latitude"], errors="coerce")
    data["Longitude"] = pd.to_numeric(data["Longitude"], errors="coerce")

    # 99.99 was flagged as a suspected special value during the data audit.
    # Preserve the source column, but do not use this value in analysis/model input.
    if "gwl_m_bgl_raw" in data.columns:
        raw_measurement = pd.to_numeric(data["gwl_m_bgl_raw"], errors="coerce")
        data.loc[raw_measurement.eq(99.99), "gwl_m_bgl"] = np.nan
    else:
        data.loc[data["gwl_m_bgl"].eq(99.99), "gwl_m_bgl"] = np.nan

    for column in ["Station", "District"]:
        data[column] = data[column].astype("string").str.strip()

    data = data.dropna(
        subset=["observation_datetime", "Latitude", "Longitude"]
    ).copy()
    data["year"] = data["observation_datetime"].dt.year
    data["month"] = data["observation_datetime"].dt.month
    return data


@st.cache_resource(show_spinner="Loading prediction model...")
def load_model(path: str):
    return joblib.load(path)


if not DATA_PATH.exists():
    st.error(
        "Dataset not found. Ensure the repository contains "
        "data/Maharashtra_Groundwater_Cleaned_1996_2020.csv."
    )
    st.stop()

if not MODEL_PATH.exists():
    st.error("Prediction model not found. Ensure the models folder is uploaded to GitHub.")
    st.stop()

try:
    df = load_data(str(DATA_PATH))
    model = load_model(str(MODEL_PATH))
except Exception as exc:
    st.error(f"Unable to load the project data or model: {exc}")
    st.stop()

valid = df.dropna(subset=["gwl_m_bgl"]).copy()
if valid.empty:
    st.error("No valid groundwater measurements are available.")
    st.stop()


# -----------------------------------------------------------------------------
# App heading
# -----------------------------------------------------------------------------
st.title("💧 Maharashtra Groundwater Intelligence")
st.markdown(
    "A simple groundwater monitoring and estimation tool using historical "
    "Central Ground Water Board (CGWB) observations, 1996–2020."
)


# -----------------------------------------------------------------------------
# 1. KPI cards
# -----------------------------------------------------------------------------
st.subheader("Dataset at a glance")

record_count = len(df)
valid_count = len(valid)
location_count = df[["Latitude", "Longitude"]].drop_duplicates().shape[0]
district_count = df["District"].nunique()
median_depth = valid["gwl_m_bgl"].median()

kpis = [
    ("Total observations", f"{record_count:,}"),
    ("Valid measurements", f"{valid_count:,}"),
    ("Monitoring locations", f"{location_count:,}"),
    ("Districts covered", f"{district_count:,}"),
]

columns = st.columns(4, gap="medium")
for column, (label, value) in zip(columns, kpis):
    with column:
        st.markdown(
            f"<div class='kpi-card'><div class='kpi-label'>{label}</div>"
            f"<div class='kpi-value'>{value}</div></div>",
            unsafe_allow_html=True,
        )

st.caption(
    f"Historical period: {df['observation_datetime'].min():%d %b %Y} to "
    f"{df['observation_datetime'].max():%d %b %Y}  |  "
    f"Median groundwater depth: {median_depth:.2f} m bgl  |  "
    "20 measurements recorded as 99.99 are excluded from valid measurements."
)


# -----------------------------------------------------------------------------
# 2. Maharashtra monitoring-location map
# -----------------------------------------------------------------------------
st.divider()
st.subheader("Groundwater monitoring locations in Maharashtra")
st.markdown(
    "Each point represents a unique latitude–longitude pair. "
    "Colour indicates the median recorded groundwater depth at that coordinate."
)

map_data = (
    valid.groupby(["Latitude", "Longitude"], as_index=False)
    .agg(
        Median_Depth=("gwl_m_bgl", "median"),
        Observation_Count=("gwl_m_bgl", "count"),
        District=("District", "first"),
        Station=("Station", lambda values: ", ".join(sorted(set(values.dropna().astype(str)))[:4])),
    )
)

map_fig = px.scatter_geo(
    map_data,
    lat="Latitude",
    lon="Longitude",
    color="Median_Depth",
    hover_name="District",
    hover_data={
        "Station": True,
        "Median_Depth": ":.2f",
        "Observation_Count": True,
        "Latitude": False,
        "Longitude": False,
    },
    color_continuous_scale="YlOrRd",
    labels={
        "Median_Depth": "Median depth (m bgl)",
        "Observation_Count": "Measurements",
    },
)
map_fig.update_traces(
    marker={"size": 7, "opacity": 0.82, "line": {"width": 0.35, "color": "#334155"}}
)
map_fig.update_geos(
    projection_type="mercator",
    lonaxis_range=[72.4, 81.2],
    lataxis_range=[15.2, 22.2],
    showcountries=True,
    showland=True,
    landcolor="#F8FAFC",
    showocean=True,
    oceancolor="#EAF3F8",
    showcoastlines=True,
    coastlinecolor="#64748B",
    center={"lat": 19.4, "lon": 76.2},
)
map_fig.update_layout(
    template="plotly_white",
    height=620,
    margin={"l": 10, "r": 10, "t": 25, "b": 10},
    coloraxis_colorbar={"title": "Depth<br>(m bgl)"},
)
st.plotly_chart(map_fig, use_container_width=True, config={"displayModeBar": True})
st.caption(
    "This is a monitoring-location map, not an official taluka groundwater-stress map. "
    "A greater m bgl value means groundwater is deeper below the ground surface."
)


# -----------------------------------------------------------------------------
# 3. User-input prediction form
# -----------------------------------------------------------------------------
st.divider()
st.subheader("Estimate the next groundwater measurement")
st.markdown(
    "Enter the previous groundwater reading, the time until the next reading, "
    "the expected observation month and the monitoring location coordinates."
)
st.info(
    "The model was trained on historical observations from 1996–2020. "
    "This is an educational estimate based on historical patterns, not a live "
    "groundwater forecast or an official water-stress assessment."
)

month_names = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December"
]

with st.form("groundwater_prediction_form"):
    input_col1, input_col2 = st.columns(2, gap="large")

    with input_col1:
        previous_gwl = st.number_input(
            "Previous groundwater depth (m bgl)",
            min_value=-0.9,
            max_value=98.0,
            value=5.0,
            step=0.1,
            help="Enter the most recent measured groundwater depth. Higher m bgl means deeper groundwater.",
        )
        gap_days = st.number_input(
            "Days until the next measurement",
            min_value=1,
            max_value=550,
            value=90,
            step=1,
        )
        target_month_name = st.selectbox(
            "Month of the next measurement",
            options=month_names,
            index=4,
        )

    with input_col2:
        latitude = st.number_input(
            "Monitoring location latitude",
            min_value=15.6666,
            max_value=21.8267,
            value=19.4200,
            step=0.0001,
            format="%.6f",
            help="Enter a Maharashtra monitoring location latitude within the dataset's extent.",
        )
        longitude = st.number_input(
            "Monitoring location longitude",
            min_value=72.7333,
            max_value=80.7612,
            value=76.2660,
            step=0.0001,
            format="%.6f",
            help="Enter a Maharashtra monitoring location longitude within the dataset's extent.",
        )
        st.markdown(
            "<p class='section-note'>Use the coordinates of the monitoring location. "
            "The defaults are example coordinates within the study area.</p>",
            unsafe_allow_html=True,
        )

    submitted = st.form_submit_button(
        "Estimate groundwater depth",
        type="primary",
        use_container_width=True,
    )

if submitted:
    target_month = month_names.index(target_month_name) + 1
    input_features = pd.DataFrame(
        [{
            "previous_gwl": float(previous_gwl),
            "gap_days": float(gap_days),
            "month_sin": math.sin(2 * math.pi * target_month / 12),
            "month_cos": math.cos(2 * math.pi * target_month / 12),
            "Latitude": float(latitude),
            "Longitude": float(longitude),
        }]
    )

    try:
        estimate = float(model.predict(input_features)[0])
        difference = estimate - float(previous_gwl)

        st.success(f"Estimated next groundwater depth: **{estimate:.2f} m bgl**")
        result_col1, result_col2 = st.columns(2)
        result_col1.metric("Estimated depth", f"{estimate:.2f} m bgl")
        result_col2.metric("Difference from previous reading", f"{difference:+.2f} m")

        if difference > 0.05:
            st.write("The estimate is deeper than the previous reading.")
        elif difference < -0.05:
            st.write("The estimate is shallower than the previous reading.")
        else:
            st.write("The estimate is approximately unchanged from the previous reading.")
    except Exception as exc:
        st.error(f"Prediction could not be generated: {exc}")


# -----------------------------------------------------------------------------
# Footer
# -----------------------------------------------------------------------------
st.divider()
st.caption(
    "Data source: Central Ground Water Board (CGWB), Maharashtra manual groundwater "
    "observations, 1996–2020. For academic demonstration only."
)
