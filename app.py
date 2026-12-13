from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
import json
import math

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# -----------------------------------------------------------------------------
# Page configuration and styling
# -----------------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
DATA_PATH = APP_DIR / "data" / "Maharashtra_Groundwater_Cleaned_1996_2020.csv"
MODEL_PATH = APP_DIR / "models" / "groundwater_rf_model.joblib"
METRICS_PATH = APP_DIR / "models" / "model_metrics.json"

st.set_page_config(
    page_title="Maharashtra Groundwater Intelligence",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.4rem; padding-bottom: 2rem;}
      .app-subtitle {color: #64748b; font-size: 0.96rem; margin-top: -0.4rem;}
      div[data-testid="stMetric"] {background: #f8fafc; border: 1px solid #e2e8f0;
        padding: 0.85rem 1rem; border-radius: 0.8rem;}
      .info-note {background: #eff6ff; border-left: 4px solid #3b82f6;
        padding: 0.8rem 1rem; border-radius: 0.35rem; color: #1e3a8a;}
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Data loading and preparation
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading Maharashtra groundwater data...")
def load_data(csv_path: str) -> pd.DataFrame:
    data = pd.read_csv(csv_path, low_memory=False)

    # Accept both the cleaned project CSV and the original CGWB CSV.
    rename_map = {
        "Data Acquisition Time": "observation_datetime",
        "Groundwater Level Quarterly Manual (meter)": "gwl_m_bgl",
    }
    data = data.rename(columns=rename_map)

    if "observation_datetime" not in data.columns:
        raise ValueError("The dataset does not contain an observation date column.")
    if "gwl_m_bgl" not in data.columns:
        raise ValueError("The dataset does not contain a groundwater-level column.")

    data["observation_datetime"] = pd.to_datetime(
        data["observation_datetime"], errors="coerce", dayfirst=True
    )
    data["gwl_m_bgl"] = pd.to_numeric(data["gwl_m_bgl"], errors="coerce")

    # Preserve the original value for traceability, and treat 99.99 as the
    # suspected special value identified during the project's data audit.
    if "gwl_m_bgl_raw" not in data.columns:
        data["gwl_m_bgl_raw"] = data["gwl_m_bgl"]
    if "suspected_99_99" not in data.columns:
        data["suspected_99_99"] = data["gwl_m_bgl_raw"].eq(99.99)
    data.loc[data["gwl_m_bgl_raw"].eq(99.99), "gwl_m_bgl"] = np.nan

    for column in ["Station", "District", "Tehsil", "Block", "Village"]:
        if column not in data.columns:
            data[column] = "Unknown"
        data[column] = data[column].astype("string").str.strip().replace("-", pd.NA)
        data[column] = data[column].fillna("Unknown")

    for column in ["Latitude", "Longitude"]:
        if column not in data.columns:
            raise ValueError(f"The dataset does not contain {column}.")
        data[column] = pd.to_numeric(data[column], errors="coerce")

    if "District LGD Code" not in data.columns:
        data["District LGD Code"] = "Unknown"

    data["year"] = data["observation_datetime"].dt.year
    data["month"] = data["observation_datetime"].dt.month

    # A stable analysis key for this single source dataset. It is not an
    # official CGWB well identifier.
    if "Monitoring_Series_ID" not in data.columns:
        data["Monitoring_Series_ID"] = (
            data["Station"].astype(str)
            + "|" + data["District LGD Code"].astype(str)
            + "|" + data["Latitude"].map(lambda x: f"{x:.8f}" if pd.notna(x) else "NA")
            + "|" + data["Longitude"].map(lambda x: f"{x:.8f}" if pd.notna(x) else "NA")
        )

    data = data.dropna(subset=["observation_datetime", "Latitude", "Longitude"]).copy()
    return data


@st.cache_data(show_spinner=False)
def load_model_metrics(metrics_path: str) -> dict:
    with open(metrics_path, "r", encoding="utf-8") as handle:
        return json.load(handle)


@st.cache_resource(show_spinner="Loading the trained groundwater model...")
def load_model(model_path: str):
    return joblib.load(model_path)


def make_site_label(row: pd.Series) -> str:
    return (
        f"{row['Station']} — {row['District']} "
        f"({row['Latitude']:.3f}, {row['Longitude']:.3f})"
    )


def season_summary(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build matched same-series, same-year April/May vs November summaries."""
    seasonal = data.dropna(subset=["gwl_m_bgl", "Monitoring_Series_ID"]).copy()
    seasonal = seasonal[seasonal["month"].isin([4, 5, 11])].copy()
    seasonal["Comparison_Period"] = np.where(
        seasonal["month"].isin([4, 5]), "Pre-monsoon", "Post-monsoon"
    )

    series_year = (
        seasonal.groupby(["Monitoring_Series_ID", "year", "Comparison_Period"])["gwl_m_bgl"]
        .median()
        .unstack("Comparison_Period")
        .reindex(columns=["Pre-monsoon", "Post-monsoon"])
        .dropna()
        .reset_index()
    )

    if series_year.empty:
        return series_year, pd.DataFrame()

    per_series = (
        series_year.groupby("Monitoring_Series_ID")
        .agg(
            Pre_Monsoon_Mean=("Pre-monsoon", "mean"),
            Post_Monsoon_Mean=("Post-monsoon", "mean"),
            Matched_Years=("year", "nunique"),
        )
        .reset_index()
    )
    per_series = per_series[per_series["Matched_Years"] >= 3].copy()
    per_series["Depth_Difference"] = (
        per_series["Pre_Monsoon_Mean"] - per_series["Post_Monsoon_Mean"]
    )
    return series_year, per_series


# -----------------------------------------------------------------------------
# Load project data
# -----------------------------------------------------------------------------
st.title("💧 Maharashtra Groundwater Intelligence")
st.markdown(
    "Historical groundwater monitoring, seasonal analysis and exploratory prediction "
    "for Maharashtra."
    "<p class='app-subtitle'>Central Ground Water Board (CGWB) manual observations, 1996–2020</p>",
    unsafe_allow_html=True,
)

if not DATA_PATH.exists():
    st.error(
        "The project dataset was not found. Place the cleaned CSV at "
        "data/Maharashtra_Groundwater_Cleaned_1996_2020.csv in this project folder."
    )
    uploaded = st.file_uploader("Or upload the cleaned groundwater CSV", type=["csv"])
    if uploaded is None:
        st.stop()
    df = pd.read_csv(uploaded, low_memory=False)
    # Use the same normalization path as the standard loader via a temporary
    # in-memory CSV is unnecessary; apply essential conversions here.
    df = df.rename(columns={
        "Data Acquisition Time": "observation_datetime",
        "Groundwater Level Quarterly Manual (meter)": "gwl_m_bgl",
    })
    df["observation_datetime"] = pd.to_datetime(df["observation_datetime"], errors="coerce", dayfirst=True)
    df["gwl_m_bgl"] = pd.to_numeric(df["gwl_m_bgl"], errors="coerce")
    if "gwl_m_bgl_raw" not in df.columns:
        df["gwl_m_bgl_raw"] = df["gwl_m_bgl"]
    df.loc[df["gwl_m_bgl_raw"].eq(99.99), "gwl_m_bgl"] = np.nan
    for col in ["Station", "District", "Tehsil", "Block", "Village"]:
        if col not in df.columns:
            df[col] = "Unknown"
        df[col] = df[col].astype("string").str.strip().replace("-", pd.NA).fillna("Unknown")
    if "Monitoring_Series_ID" not in df.columns:
        df["Monitoring_Series_ID"] = (
            df["Station"].astype(str) + "|" + df["District LGD Code"].astype(str)
            + "|" + df["Latitude"].map(lambda x: f"{x:.8f}")
            + "|" + df["Longitude"].map(lambda x: f"{x:.8f}")
        )
    df["year"] = df["observation_datetime"].dt.year
    df["month"] = df["observation_datetime"].dt.month
else:
    df = load_data(str(DATA_PATH))

if df.empty:
    st.error("The dataset contains no valid records after date and coordinate validation.")
    st.stop()

valid = df.dropna(subset=["gwl_m_bgl"]).copy()
if valid.empty:
    st.error("No valid groundwater measurements are available in the dataset.")
    st.stop()

# -----------------------------------------------------------------------------
# Sidebar filters
# -----------------------------------------------------------------------------
with st.sidebar:
    st.header("Explore the data")
    min_year = int(df["year"].min())
    max_year = int(df["year"].max())
    selected_years = st.slider(
        "Observation years",
        min_value=min_year,
        max_value=max_year,
        value=(min_year, max_year),
        step=1,
    )
    districts = sorted(df["District"].dropna().astype(str).unique().tolist())
    selected_districts = st.multiselect(
        "Districts",
        options=districts,
        default=[],
        help="Leave empty to include all districts.",
    )
    st.divider()
    st.caption("Data source: CGWB Maharashtra manual groundwater observations.")
    st.caption("The historical dataset ends in November 2020.")

filtered = df[df["year"].between(selected_years[0], selected_years[1])].copy()
if selected_districts:
    filtered = filtered[filtered["District"].isin(selected_districts)].copy()
filtered_valid = filtered.dropna(subset=["gwl_m_bgl"]).copy()

# -----------------------------------------------------------------------------
# Application tabs
# -----------------------------------------------------------------------------
overview_tab, map_tab, district_tab, station_tab, seasonal_tab, prediction_tab = st.tabs([
    "Overview", "Monitoring Map", "District Analysis", "Station Explorer", "Seasonal Analysis", "Prediction"
])

with overview_tab:
    st.subheader("Monitoring overview")
    unique_locations = filtered[["Latitude", "Longitude"]].drop_duplicates().shape[0]
    district_count = filtered["District"].nunique()
    median_depth = filtered_valid["gwl_m_bgl"].median()
    mean_depth = filtered_valid["gwl_m_bgl"].mean()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Observations", f"{len(filtered):,}")
    c2.metric("Monitoring locations", f"{unique_locations:,}")
    c3.metric("Districts", f"{district_count:,}")
    c4.metric("Median depth", f"{median_depth:.2f} m bgl" if pd.notna(median_depth) else "N/A")

    st.caption(
        f"Filtered period: {selected_years[0]}–{selected_years[1]} | "
        f"Mean groundwater depth: {mean_depth:.2f} m bgl | "
        f"Valid measurements: {len(filtered_valid):,}"
    )

    annual = (
        filtered_valid.groupby("year")
        .agg(
            Median_GWL=("gwl_m_bgl", "median"),
            Mean_GWL=("gwl_m_bgl", "mean"),
            Observations=("gwl_m_bgl", "count"),
        )
        .reset_index()
    )
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=annual["year"], y=annual["Median_GWL"],
        mode="lines+markers", name="Annual median"
    ))
    fig.add_trace(go.Scatter(
        x=annual["year"], y=annual["Mean_GWL"],
        mode="lines+markers", name="Annual mean", line=dict(dash="dot")
    ))
    fig.update_layout(
        title="Annual groundwater-depth summary",
        xaxis_title="Year", yaxis_title="Depth (m below ground level)",
        template="plotly_white", height=430, hovermode="x unified",
    )
    st.plotly_chart(fig, use_container_width=True)

    count_fig = px.bar(
        annual, x="year", y="Observations",
        title="Annual number of recorded measurements",
        labels={"year": "Year", "Observations": "Measurements"},
    )
    count_fig.update_layout(template="plotly_white", height=320)
    st.plotly_chart(count_fig, use_container_width=True)

    st.info(
        "Annual statistics summarize the measurements available in each year. "
        "Changes in monitoring coverage can influence these summaries; they should not be read as a direct state-wide depletion measure."
    )

with map_tab:
    st.subheader("Groundwater monitoring locations")
    map_data = (
        filtered_valid.groupby(["Latitude", "Longitude"])
        .agg(
            Median_GWL=("gwl_m_bgl", "median"),
            Observation_Count=("gwl_m_bgl", "count"),
            District=("District", "first"),
            Stations=("Station", lambda x: ", ".join(sorted(set(x.astype(str)))[:4])),
        )
        .reset_index()
    )
    if map_data.empty:
        st.warning("No valid groundwater measurements for the selected filters.")
    else:
        map_fig = px.scatter_geo(
            map_data,
            lat="Latitude", lon="Longitude",
            color="Median_GWL", size="Observation_Count",
            hover_name="District",
            hover_data={
                "Stations": True,
                "Median_GWL": ":.2f",
                "Observation_Count": True,
                "Latitude": False,
                "Longitude": False,
            },
            color_continuous_scale="YlOrRd",
            size_max=13,
            title="Median recorded groundwater depth by monitoring coordinate",
        )
        map_fig.update_geos(
            projection_type="mercator",
            lonaxis_range=[72.4, 81.7],
            lataxis_range=[15.2, 22.1],
            showcountries=True,
            showland=True,
            landcolor="rgb(245,247,250)",
            showocean=True,
            oceancolor="rgb(232,242,250)",
        )
        map_fig.update_layout(template="plotly_white", height=700)
        st.plotly_chart(map_fig, use_container_width=True)
        st.caption(
            "Marker colour represents median measured depth (m bgl); marker size represents the number of observations. "
            "This is a coordinate map, not an official groundwater-stress classification map or administrative boundary map."
        )

with district_tab:
    st.subheader("District-wise comparison")
    district_summary = (
        filtered_valid.groupby("District")
        .agg(
            Median_GWL=("gwl_m_bgl", "median"),
            Mean_GWL=("gwl_m_bgl", "mean"),
            Observations=("gwl_m_bgl", "count"),
        )
        .reset_index()
    )
    district_locs = (
        filtered[["District", "Latitude", "Longitude"]]
        .drop_duplicates()
        .groupby("District").size()
        .rename("Monitoring_Locations")
        .reset_index()
    )
    district_summary = district_summary.merge(district_locs, on="District", how="left")

    metric_choice = st.radio(
        "Compare districts by",
        ["Median groundwater depth", "Mean groundwater depth", "Observation count"],
        horizontal=True,
    )
    metric_map = {
        "Median groundwater depth": "Median_GWL",
        "Mean groundwater depth": "Mean_GWL",
        "Observation count": "Observations",
    }
    metric_col = metric_map[metric_choice]
    plot_df = district_summary.sort_values(metric_col, ascending=True)
    district_fig = px.bar(
        plot_df, x=metric_col, y="District", orientation="h",
        hover_data=["Median_GWL", "Mean_GWL", "Observations", "Monitoring_Locations"],
        title=metric_choice,
        labels={metric_col: metric_choice, "District": "District"},
    )
    district_fig.update_layout(template="plotly_white", height=max(550, 27 * len(plot_df)))
    st.plotly_chart(district_fig, use_container_width=True)
    st.dataframe(
        district_summary.sort_values("Median_GWL", ascending=False).round(2),
        use_container_width=True, hide_index=True,
    )
    st.caption(
        "A greater depth means groundwater is farther below the ground surface. "
        "These descriptive comparisons do not by themselves determine official groundwater stress."
    )

with station_tab:
    st.subheader("Explore an individual monitoring series")
    station_data = filtered_valid.copy()
    metadata = (
        station_data.groupby("Monitoring_Series_ID")
        .agg(
            Station=("Station", "first"),
            District=("District", "first"),
            Latitude=("Latitude", "first"),
            Longitude=("Longitude", "first"),
        )
        .reset_index()
    )
    metadata["Label"] = metadata.apply(make_site_label, axis=1)
    if metadata.empty:
        st.warning("No monitoring series are available for the selected filters.")
    else:
        label_to_id = dict(zip(metadata["Label"], metadata["Monitoring_Series_ID"]))
        selected_label = st.selectbox("Select monitoring station", list(label_to_id.keys()))
        selected_id = label_to_id[selected_label]
        selected_station = station_data[
            station_data["Monitoring_Series_ID"] == selected_id
        ].sort_values("observation_datetime")

        latest = selected_station.dropna(subset=["gwl_m_bgl"]).tail(1)
        if not latest.empty:
            latest_row = latest.iloc[0]
            a, b, c = st.columns(3)
            a.metric("Latest recorded depth", f"{latest_row['gwl_m_bgl']:.2f} m bgl")
            b.metric("Latest observation", latest_row["observation_datetime"].strftime("%d %b %Y"))
            c.metric("Available measurements", f"{len(selected_station):,}")

        station_fig = px.line(
            selected_station,
            x="observation_datetime", y="gwl_m_bgl",
            markers=True,
            title=f"Historical groundwater measurements – {selected_label}",
            labels={
                "observation_datetime": "Observation date",
                "gwl_m_bgl": "Groundwater depth (m bgl)",
            },
        )
        station_fig.update_layout(template="plotly_white", height=480)
        st.plotly_chart(station_fig, use_container_width=True)
        st.dataframe(
            selected_station[["observation_datetime", "gwl_m_bgl"]].sort_values(
                "observation_datetime", ascending=False
            ),
            use_container_width=True, hide_index=True,
        )

with seasonal_tab:
    st.subheader("Pre-monsoon and post-monsoon comparison")
    season_source = filtered_valid.copy()
    season_source = season_source[season_source["month"].isin([4, 5, 11])]
    season_source["Comparison_Period"] = np.where(
        season_source["month"].isin([4, 5]), "Pre-monsoon", "Post-monsoon"
    )
    series_year = (
        season_source.groupby(["Monitoring_Series_ID", "year", "Comparison_Period"])["gwl_m_bgl"]
        .median().unstack("Comparison_Period")
        .reindex(columns=["Pre-monsoon", "Post-monsoon"])
        .dropna().reset_index()
    )
    per_series = (
        series_year.groupby("Monitoring_Series_ID")
        .agg(
            Pre_Monsoon_Mean=("Pre-monsoon", "mean"),
            Post_Monsoon_Mean=("Post-monsoon", "mean"),
            Matched_Years=("year", "nunique"),
        ).reset_index()
    )
    per_series = per_series[per_series["Matched_Years"] >= 3].copy()
    per_series["Depth_Difference"] = per_series["Pre_Monsoon_Mean"] - per_series["Post_Monsoon_Mean"]

    if per_series.empty:
        st.warning("Insufficient matched seasonal observations for these filters.")
    else:
        try:
            from scipy import stats
            t_stat, p_value = stats.ttest_rel(
                per_series["Pre_Monsoon_Mean"],
                per_series["Post_Monsoon_Mean"],
            )
        except Exception:
            t_stat, p_value = np.nan, np.nan

        x1, x2, x3, x4 = st.columns(4)
        x1.metric("Matched series", f"{len(per_series):,}")
        x2.metric("Pre-monsoon mean", f"{per_series['Pre_Monsoon_Mean'].mean():.2f} m")
        x3.metric("Post-monsoon mean", f"{per_series['Post_Monsoon_Mean'].mean():.2f} m")
        x4.metric("Mean depth difference", f"{per_series['Depth_Difference'].mean():.2f} m")

        box_data = per_series.melt(
            id_vars="Monitoring_Series_ID",
            value_vars=["Pre_Monsoon_Mean", "Post_Monsoon_Mean"],
            var_name="Period", value_name="Groundwater_Depth",
        )
        box_data["Period"] = box_data["Period"].map({
            "Pre_Monsoon_Mean": "Pre-monsoon",
            "Post_Monsoon_Mean": "Post-monsoon",
        })
        season_fig = px.box(
            box_data, x="Period", y="Groundwater_Depth", color="Period",
            title="Matched monitoring-series seasonal depth comparison",
            labels={"Groundwater_Depth": "Depth (m bgl)"},
        )
        season_fig.update_layout(template="plotly_white", showlegend=False, height=430)
        st.plotly_chart(season_fig, use_container_width=True)

        st.write(f"**Paired t-test:** t = {t_stat:.3f}; p-value = {p_value:.3g}")
        st.caption(
            "Each monitoring series contributes one average pre-monsoon and one average post-monsoon value, "
            "based on years with both periods available (at least three matched years). "
            "A positive depth difference means the post-monsoon water table was shallower on average. "
            "This is an observed seasonal association, not proof of rainfall causation."
        )

with prediction_tab:
    st.subheader("Exploratory groundwater-level estimation")
    st.markdown(
        "The model estimates the next recorded groundwater depth using the previous measurement, "
        "the time gap, the expected observation month and the station coordinates."
    )
    st.warning(
        "This dataset ends in November 2020. The model is a historical, retrospective demonstration; "
        "it does not provide a current 2026 groundwater forecast or official water-stress assessment."
    )

    if not MODEL_PATH.exists() or not METRICS_PATH.exists():
        st.error("The trained model files are missing from the models folder.")
    else:
        metrics = load_model_metrics(str(METRICS_PATH))
        model = load_model(str(MODEL_PATH))
        prediction_sites = (
            valid.dropna(subset=["gwl_m_bgl"])
            .sort_values("observation_datetime")
            .groupby("Monitoring_Series_ID")
            .tail(1)
            .copy()
        )
        prediction_sites["Label"] = prediction_sites.apply(make_site_label, axis=1)
        site_labels = prediction_sites["Label"].tolist()
        site_lookup = prediction_sites.set_index("Label")

        if not site_labels:
            st.warning("No stations with valid groundwater measurements are available.")
        else:
            selected_prediction_site = st.selectbox(
                "Select a monitoring station for an example estimate",
                site_labels,
                key="prediction_site",
            )
            last_row = site_lookup.loc[selected_prediction_site]
            last_date = pd.Timestamp(last_row["observation_datetime"])
            default_target = (last_date + pd.Timedelta(days=90)).date()
            min_target = (last_date + pd.Timedelta(days=1)).date()
            max_target = (last_date + pd.Timedelta(days=550)).date()

            st.write(
                f"Latest historical reading: **{last_row['gwl_m_bgl']:.2f} m bgl** "
                f"on **{last_date.strftime('%d %b %Y')}**."
            )
            target_date = st.date_input(
                "Illustrative next observation date",
                value=default_target,
                min_value=min_target,
                max_value=max_target,
            )
            gap_days = (target_date - last_date.date()).days

            if st.button("Estimate groundwater depth", type="primary"):
                target_month = target_date.month
                features = pd.DataFrame([{
                    "previous_gwl": float(last_row["gwl_m_bgl"]),
                    "gap_days": float(gap_days),
                    "month_sin": math.sin(2 * math.pi * target_month / 12),
                    "month_cos": math.cos(2 * math.pi * target_month / 12),
                    "Latitude": float(last_row["Latitude"]),
                    "Longitude": float(last_row["Longitude"]),
                }])
                estimate = float(model.predict(features)[0])
                st.success(f"Estimated next recorded groundwater depth: **{estimate:.2f} metres bgl**")
                st.caption(
                    "This is a model estimate conditional on the selected historical reading and date interval. "
                    "It should not be used for operational water-resource decisions."
                )

        st.markdown("#### Retrospective model validation")
        metric_cols = st.columns(3)
        metric_cols[0].metric("MAE", f"{metrics['mae_m']:.2f} m")
        metric_cols[1].metric("RMSE", f"{metrics['rmse_m']:.2f} m")
        metric_cols[2].metric("R²", f"{metrics['r2']:.3f}")
        st.caption(
            f"Chronological holdout: train on observations through {metrics['train_period']} and test on {metrics['test_period']}. "
            f"Training samples: {metrics['train_samples']:,}; test samples: {metrics['test_samples']:,}. "
            "The deployed model is refitted on all eligible historical records after the holdout evaluation."
        )

# -----------------------------------------------------------------------------
# Footer
# -----------------------------------------------------------------------------
st.divider()
st.caption(
    "Data: Central Ground Water Board (CGWB), Maharashtra manual groundwater observations, 1996–2020. "
    "This educational application is intended for exploratory analysis and is not an official groundwater-stress assessment tool."
)
