
import os
import json
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import requests
import plotly.express as px
import boto3


# ============================
# Config
# ============================

API_URL = os.environ.get(
    "API_URL",
    "http://127.0.0.1:8000/predict"
)

S3_BUCKET = os.getenv(
    "S3_BUCKET",
    "house-price-prediction556"
)

REGION = os.getenv(
    "AWS_REGION",
    "ap-southeast-2"
)

s3 = boto3.client("s3", region_name=REGION)


# ============================
# S3 Download Utility
# ============================

def load_from_s3(key, local_path):
    """Download from S3 if not already cached locally."""

    local_path = Path(local_path)

    if not local_path.exists():

        os.makedirs(
            local_path.parent,
            exist_ok=True
        )

        st.info(f"📥 Downloading {key} from S3…")

        s3.download_file(
            S3_BUCKET,
            key,
            str(local_path)
        )

    return str(local_path)


# ============================
# File Paths
# ============================

HOLDOUT_ENGINEERED_PATH = load_from_s3(
    "processed/feature_engineered_holdout.csv",
    "data/processed/feature_engineered_holdout.csv"
)

HOLDOUT_META_PATH = load_from_s3(
    "processed/cleaning_holdout.csv",
    "data/processed/cleaning_holdout.csv"
)


# ============================
# JSON Payload Cleaning
# ============================

def prepare_payload(df):
    """
    Convert a DataFrame into JSON-compatible records.

    NaN, positive infinity and negative infinity
    are converted to JSON null values.
    """

    clean_df = df.copy()

    clean_df = clean_df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    payload = json.loads(
        clean_df.to_json(
            orient="records",
            double_precision=15
        )
    )

    # Validate JSON compatibility
    json.dumps(payload, allow_nan=False)

    return payload


# ============================
# API Prediction Utility
# ============================

def get_predictions(df):
    """Send cleaned records to FastAPI."""

    payload = prepare_payload(df)

    response = requests.post(
        API_URL,
        json=payload,
        timeout=60
    )

    response.raise_for_status()

    result = response.json()

    if "error" in result:
        raise RuntimeError(result["error"])

    predictions = result.get("predictions", [])
    actuals = result.get("actuals")

    if len(predictions) != len(df):
        raise ValueError(
            f"Prediction count mismatch. "
            f"Expected {len(df)}, "
            f"received {len(predictions)}."
        )

    return predictions, actuals


# ============================
# Data Loading
# ============================

@st.cache_data
def load_data():

    fe = pd.read_csv(
        HOLDOUT_ENGINEERED_PATH
    )

    meta = pd.read_csv(
        HOLDOUT_META_PATH,
        parse_dates=["date"]
    )[["date", "city_full"]]

    if len(fe) != len(meta):

        raise ValueError(
            "Engineered and metadata holdout "
            "datasets have different row counts. "
            "Verify dataset alignment."
        )

    fe = fe.reset_index(drop=True)
    meta = meta.reset_index(drop=True)

    disp = pd.DataFrame(index=fe.index)

    disp["date"] = meta["date"]
    disp["region"] = meta["city_full"]
    disp["year"] = disp["date"].dt.year
    disp["month"] = disp["date"].dt.month

    disp["actual_price"] = pd.to_numeric(
        fe["price"],
        errors="coerce"
    )

    return fe, disp


fe_df, disp_df = load_data()


# ============================
# Dashboard UI
# ============================

st.title(
    "🏠 Housing Price Prediction — Holdout Explorer"
)

years = sorted(
    disp_df["year"]
    .dropna()
    .astype(int)
    .unique()
)

months = list(range(1, 13))

regions = ["All"] + sorted(
    disp_df["region"].dropna().unique()
)

col1, col2, col3 = st.columns(3)

with col1:
    year = st.selectbox(
        "Select Year",
        years,
        index=0
    )

with col2:
    month = st.selectbox(
        "Select Month",
        months,
        index=0
    )

with col3:
    region = st.selectbox(
        "Select Region",
        regions,
        index=0
    )


# ============================
# Prediction
# ============================

if st.button("Show Predictions 🚀"):

    mask = (
        (disp_df["year"] == year)
        & (disp_df["month"] == month)
    )

    if region != "All":
        mask &= disp_df["region"] == region

    idx = disp_df.index[mask]

    if len(idx) == 0:

        st.warning(
            "No data found for these filters."
        )

    else:

        st.write(
            f"📅 Running predictions for "
            f"**{year}-{month:02d}** | "
            f"Region: **{region}**"
        )

        try:

            with st.spinner(
                "Generating predictions..."
            ):

                # ============================
                # Monthly Predictions
                # ============================

                preds, actuals = get_predictions(
                    fe_df.loc[idx]
                )

                view = disp_df.loc[
                    idx,
                    [
                        "date",
                        "region",
                        "actual_price"
                    ]
                ].copy()

                # Assign predictions before sorting
                view["prediction"] = pd.to_numeric(
                    pd.Series(
                        preds,
                        index=view.index
                    ),
                    errors="coerce"
                )

                if (
                    actuals is not None
                    and len(actuals) == len(view)
                ):

                    view["actual_price"] = pd.to_numeric(
                        pd.Series(
                            actuals,
                            index=view.index
                        ),
                        errors="coerce"
                    )

                view = view.sort_values("date")

                # ============================
                # Metrics
                # ============================

                valid = view[
                    ["actual_price", "prediction"]
                ].replace(
                    [np.inf, -np.inf],
                    np.nan
                ).dropna()

                errors = (
                    valid["prediction"]
                    - valid["actual_price"]
                )

                mae = errors.abs().mean()

                rmse = np.sqrt(
                    (errors ** 2).mean()
                )

                pct_data = valid[
                    valid["actual_price"] != 0
                ]

                avg_pct_error = (
                    (
                        (
                            pct_data["prediction"]
                            - pct_data["actual_price"]
                        ).abs()
                        / pct_data["actual_price"].abs()
                    ).mean()
                    * 100
                )

                # ============================
                # Prediction Results
                # ============================

                st.subheader(
                    "Predictions vs Actuals"
                )

                st.dataframe(
                    view[
                        [
                            "date",
                            "region",
                            "actual_price",
                            "prediction"
                        ]
                    ].reset_index(drop=True),
                    use_container_width=True
                )

                c1, c2, c3 = st.columns(3)

                with c1:

                    st.metric(
                        "MAE",
                        f"{mae:,.0f}"
                        if np.isfinite(mae)
                        else "N/A"
                    )

                with c2:

                    st.metric(
                        "RMSE",
                        f"{rmse:,.0f}"
                        if np.isfinite(rmse)
                        else "N/A"
                    )

                with c3:

                    st.metric(
                        "Avg % Error",
                        f"{avg_pct_error:.2f}%"
                        if np.isfinite(avg_pct_error)
                        else "N/A"
                    )

                # ============================
                # Yearly Trend Predictions
                # ============================

                yearly_mask = (
                    disp_df["year"] == year
                )

                if region != "All":

                    yearly_mask &= (
                        disp_df["region"] == region
                    )

                yearly_data = disp_df.loc[
                    yearly_mask
                ].copy()

                yearly_idx = yearly_data.index

                yearly_preds, _ = get_predictions(
                    fe_df.loc[yearly_idx]
                )

                yearly_data["prediction"] = pd.to_numeric(
                    pd.Series(
                        yearly_preds,
                        index=yearly_idx
                    ),
                    errors="coerce"
                )

                # ============================
                # Monthly Aggregation
                # ============================

                monthly_avg = (
                    yearly_data
                    .groupby("month")[
                        [
                            "actual_price",
                            "prediction"
                        ]
                    ]
                    .mean()
                    .reset_index()
                    .sort_values("month")
                )

                # ============================
                # Yearly Trend Chart
                # ============================

                chart_title = (
                    f"Yearly Trend — {year}"
                )

                if region != "All":
                    chart_title += f" — {region}"

                fig = px.line(
                    monthly_avg,
                    x="month",
                    y=[
                        "actual_price",
                        "prediction"
                    ],
                    markers=True,
                    labels={
                        "value": "Price",
                        "month": "Month",
                        "variable": "Price Type"
                    },
                    title=chart_title
                )

                fig.add_vrect(
                    x0=month - 0.5,
                    x1=month + 0.5,
                    fillcolor="red",
                    opacity=0.1,
                    layer="below",
                    line_width=0
                )

                fig.update_xaxes(
                    tickmode="linear",
                    dtick=1
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

        except requests.exceptions.Timeout:

            st.error(
                "The prediction API timed out. "
                "Try selecting an individual region."
            )

        except requests.exceptions.ConnectionError:

            st.error(
                "Unable to connect to FastAPI. "
                "Check API_URL and ECS Service Connect."
            )

        except requests.exceptions.HTTPError as e:

            st.error(
                f"API returned an HTTP error: {e}"
            )

        except Exception as e:

            st.error(
                f"Prediction failed: {e}"
            )

            st.exception(e)

else:

    st.info(
        "Choose filters and click "
        "**Show Predictions** to compute."
    )
