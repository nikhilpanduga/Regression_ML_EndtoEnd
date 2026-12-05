
import os
import json
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
import pandas as pd
import boto3

from fastapi import FastAPI, HTTPException

from src.inference_pipeline.inference import predict
from src.batch.run_monthly import run_monthly_predictions


# ============================
# Config
# ============================

S3_BUCKET = os.getenv(
    "S3_BUCKET",
    "house-price-prediction556"
)

REGION = os.getenv(
    "AWS_REGION",
    "ap-southeast-2"
)

s3 = boto3.client(
    "s3",
    region_name=REGION
)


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

        print(
            f"📥 Downloading {key} from S3…"
        )

        s3.download_file(
            S3_BUCKET,
            key,
            str(local_path)
        )

    return str(local_path)


# ============================
# Model and Dataset Paths
# ============================

MODEL_PATH = Path(
    load_from_s3(
        "models/xgb_best_model.pkl",
        "models/xgb_best_model.pkl"
    )
)

TRAIN_FE_PATH = Path(
    load_from_s3(
        "processed/feature_engineered_train.csv",
        "data/processed/feature_engineered_train.csv"
    )
)


# ============================
# Training Feature Columns
# ============================

if TRAIN_FE_PATH.exists():

    train_cols = pd.read_csv(
        TRAIN_FE_PATH,
        nrows=0
    )

    TRAIN_FEATURE_COLUMNS = [
        col
        for col in train_cols.columns
        if col != "price"
    ]

else:

    TRAIN_FEATURE_COLUMNS = None


# ============================
# JSON Response Cleaning
# ============================

def clean_numeric_values(values):
    """
    Convert invalid numeric values into JSON null.
    """

    cleaned = []

    for value in values:

        if pd.isna(value):

            cleaned.append(None)

        elif not np.isfinite(float(value)):

            cleaned.append(None)

        else:

            cleaned.append(float(value))

    return cleaned


# ============================
# FastAPI Application
# ============================

app = FastAPI(
    title="Housing Regression API",
    version="1.0.0"
)


# ============================
# Root Endpoint
# ============================

@app.get("/")
def root():

    return {
        "message": "Housing Regression API is running 🚀"
    }


# ============================
# Health Endpoint
# ============================

@app.get("/health")
def health():

    status: Dict[str, Any] = {
        "model_path": str(MODEL_PATH)
    }

    if not MODEL_PATH.exists():

        status["status"] = "unhealthy"
        status["error"] = "Model not found"

    else:

        status["status"] = "healthy"

        if TRAIN_FEATURE_COLUMNS:

            status["n_features_expected"] = len(
                TRAIN_FEATURE_COLUMNS
            )

    return status


# ============================
# Prediction Endpoint
# ============================

@app.post("/predict")
def predict_batch(data: List[Dict[str, Any]]):

    if not MODEL_PATH.exists():

        raise HTTPException(
            status_code=503,
            detail="Trained model not found."
        )

    if not data:

        raise HTTPException(
            status_code=400,
            detail="No data provided."
        )

    try:

        # Convert JSON records into DataFrame
        df = pd.DataFrame(data)

        if df.empty:

            raise HTTPException(
                status_code=400,
                detail="Input DataFrame is empty."
            )

        # Validate required features
        if TRAIN_FEATURE_COLUMNS:

            missing_columns = [
                col
                for col in TRAIN_FEATURE_COLUMNS
                if col not in df.columns
            ]

            if missing_columns:

                raise HTTPException(
                    status_code=422,
                    detail={
                        "message": "Missing required features",
                        "columns": missing_columns
                    }
                )

        # Convert invalid numerical values
        df = df.replace(
            [np.inf, -np.inf],
            np.nan
        )

        # Convert feature columns to numeric
        if TRAIN_FEATURE_COLUMNS:

            for col in TRAIN_FEATURE_COLUMNS:

                df[col] = pd.to_numeric(
                    df[col],
                    errors="raise"
                ).astype(float)

        if "price" in df.columns:

            df["price"] = pd.to_numeric(
                df["price"],
                errors="coerce"
            )

        # Run existing inference pipeline
        preds_df = predict(
            df,
            model_path=MODEL_PATH
        )

        if len(preds_df) != len(df):

            raise ValueError(
                "Inference returned an unexpected "
                "number of predictions."
            )

        # Prepare JSON-compatible response
        response = {
            "predictions": clean_numeric_values(
                preds_df["predicted_price"]
            )
        }

        if "actual_price" in preds_df.columns:

            response["actuals"] = clean_numeric_values(
                preds_df["actual_price"]
            )

        return response

    except HTTPException:

        raise

    except Exception as e:

        print(f"Prediction error: {e}")

        raise HTTPException(
            status_code=500,
            detail="Model inference failed. Check API logs."
        ) from e


# ============================
# Monthly Batch Endpoint
# ============================

@app.post("/run_batch")
def run_batch():

    try:

        preds = run_monthly_predictions()

        return {
            "status": "success",
            "rows_predicted": int(len(preds)),
            "output_dir": "data/predictions/"
        }

    except Exception as e:

        print(f"Batch prediction error: {e}")

        raise HTTPException(
            status_code=500,
            detail="Batch prediction failed."
        ) from e


# ============================
# Latest Predictions Endpoint
# ============================

@app.get("/latest_predictions")
def latest_predictions(limit: int = 5):

    pred_dir = Path("data/predictions")

    files = sorted(
        pred_dir.glob("preds_*.csv")
    )

    if not files:

        return {
            "error": "No predictions found"
        }

    latest_file = files[-1]

    df = pd.read_csv(latest_file)

    preview = df.head(limit).replace(
        [np.inf, -np.inf],
        np.nan
    )

    return {
        "file": latest_file.name,
        "rows": int(len(df)),
        "preview": json.loads(
            preview.to_json(
                orient="records",
                double_precision=15
            )
        )
    }
