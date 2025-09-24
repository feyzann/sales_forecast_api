import json
import os
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

from flask import Flask, jsonify, request
import numpy as np
import pandas as pd
from dotenv import load_dotenv

from .preprocessing import normalize, detect_and_clean_outliers
from .models.registry import get_model

# Load environment variables
load_dotenv()


app = Flask(__name__)


FREQ_MAP = {
    "weekly": "W",
    "monthly": "M",
}


DATE_ALIASES = [
    "ds",
    "date",
    "tarih",
    "datetime",
    "day",
    "gun",
    "zaman",
    "time",
]

TARGET_ALIASES = [
    "y",
    "sales",
    "satis",
    "satis_miktari",
    "quantity",
    "miktar",
    "adet",
    "amount",
    "value",
    "revenue",
]


def _detect_column_names(sample: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    keys_lower = {k.lower(): k for k in sample.keys()}

    date_key = None
    for alias in DATE_ALIASES:
        if alias in keys_lower:
            date_key = keys_lower[alias]
            break

    target_key = None
    for alias in TARGET_ALIASES:
        if alias in keys_lower:
            target_key = keys_lower[alias]
            break

    return date_key, target_key


def _map_to_ds_y(data: List[Dict[str, Any]], feature_columns: Optional[List[str]] = None) -> Tuple[Optional[List[Dict[str, Any]]], Optional[str]]:
    if not data:
        return None, "'data' must be a non-empty list"

    date_key, target_key = _detect_column_names(data[0])
    if date_key is None or target_key is None:
        return None, (
            "Unable to detect date/target columns. Supported date aliases: "
            + ", ".join(DATE_ALIASES)
            + "; target aliases: "
            + ", ".join(TARGET_ALIASES)
        )

    # Check if requested feature columns exist
    if feature_columns:
        sample_keys = set(data[0].keys())
        missing_features = [col for col in feature_columns if col not in sample_keys]
        if missing_features:
            return None, f"Missing feature columns: {', '.join(missing_features)}"

    mapped: List[Dict[str, Any]] = []
    for i, row in enumerate(data):
        if date_key not in row or target_key not in row:
            return None, f"Row {i} missing detected columns '{date_key}' or '{target_key}'"
        
        mapped_row = {"ds": row[date_key], "y": row[target_key]}
        
        # Add feature columns if requested
        if feature_columns:
            for col in feature_columns:
                if col not in row:
                    return None, f"Row {i} missing feature column '{col}'"
                mapped_row[col] = row[col]
        
        mapped.append(mapped_row)
    
    return mapped, None


def _get_valid_tokens() -> List[str]:
    """Get valid API tokens from environment variables."""
    tokens_str = os.getenv("VALID_API_TOKENS", "")
    if not tokens_str:
        return []
    return [token.strip() for token in tokens_str.split(",") if token.strip()]


def _validate_auth() -> Optional[Tuple[Dict[str, Any], int]]:
    """Validate Bearer Token or X-API-Key authentication using .env tokens."""
    
    valid_tokens = _get_valid_tokens()
    if not valid_tokens:
        # No tokens configured, skip auth (development mode)
        return None
    
    # Check Authorization header (Bearer token)
    auth_header = request.headers.get("Authorization", "")
    if auth_header.startswith("Bearer "):
        token = auth_header[7:]  # Remove "Bearer " prefix
        if token in valid_tokens:
            return None
    
    # Check X-API-Key header
    api_key = request.headers.get("X-API-Key", "")
    if api_key in valid_tokens:
        return None
    
    # No valid authentication found
    return (
        jsonify({
            "success": False,
            "error": "unauthorized",
            "message": "Invalid or missing authentication token. Use 'Authorization: Bearer <token>' or 'X-API-Key: <token>' header.",
        }),
        401,
    )


def _validate_data_sufficiency(df: pd.DataFrame, freq: str) -> Optional[Tuple[Dict[str, Any], int]]:
    """Validate if there's sufficient data for reliable predictions."""
    
    # Minimum data requirements based on frequency
    min_requirements = {
        "W": 12,  # 12 weeks minimum for weekly predictions
        "M": 6,   # 6 months minimum for monthly predictions
    }
    
    min_required = min_requirements.get(freq, 30)
    
    if len(df) < min_required:
        freq_name = {"W": "weekly", "M": "monthly"}.get(freq, "unknown")
        return (
            jsonify({
                "success": False,
                "error": "insufficient_data",
                "message": f"Reliable {freq_name} predictions require at least {min_required} data points. You provided {len(df)}.",
            }),
            422,
        )
    
    return None


def _validate_request(payload: Dict[str, Any]) -> Optional[str]:
    required_fields = ["data", "prediction_period", "prediction_frequency"]
    for field in required_fields:
        if field not in payload:
            return f"Missing required field: {field}"

    if not isinstance(payload["data"], list) or len(payload["data"]) == 0:
        return "'data' must be a non-empty list"

    # validate data items
    for i, item in enumerate(payload["data"]):
        if not isinstance(item, dict) or "ds" not in item or "y" not in item:
            return f"Each data item must be an object with 'ds' and 'y' (index {i})"
        try:
            pd.to_datetime(item["ds"])  # validate date parsable
        except Exception:
            return f"Invalid 'ds' value at index {i}: must be datetime-like"
        try:
            float(item["y"])  # validate numeric
        except Exception:
            return f"Invalid 'y' value at index {i}: must be numeric"

    # prediction period
    try:
        period = int(payload["prediction_period"])
        if period <= 0:
            return "'prediction_period' must be > 0"
    except Exception:
        return "'prediction_period' must be an integer"

    # frequency
    freq_str = str(payload["prediction_frequency"]).lower()
    if freq_str not in FREQ_MAP:
        return "'prediction_frequency' must be one of: weekly, monthly"
    
    # aggregation_level optional, but if provided must match prediction_frequency
    if "aggregation_level" in payload:
        agg_level = str(payload["aggregation_level"]).lower()
        if agg_level not in FREQ_MAP:
            return "'aggregation_level' must be one of: weekly, monthly"
        if agg_level != freq_str:
            return "'aggregation_level' must match 'prediction_frequency'"

    # model optional
    if "model" in payload and not isinstance(payload["model"], str):
        return "'model' must be a string"

    # model_params optional
    if "model_params" in payload and not isinstance(payload["model_params"], dict):
        return "'model_params' must be an object"

    # confidence_interval optional
    if "confidence_interval" in payload and not isinstance(payload["confidence_interval"], bool):
        return "'confidence_interval' must be a boolean"
    
    # feature_columns optional
    if "feature_columns" in payload:
        if not isinstance(payload["feature_columns"], list):
            return "'feature_columns' must be an array"
        for col in payload["feature_columns"]:
            if not isinstance(col, str):
                return "Each item in 'feature_columns' must be a string"
    
    # response_schema optional
    if "response_schema" in payload:
        schema = str(payload["response_schema"]).lower()
        if schema not in ["standard", "pdf_compatible"]:
            return "'response_schema' must be one of: standard, pdf_compatible"

    return None


def _prepare_dataframe(data: List[Dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(data)
    df["ds"] = pd.to_datetime(df["ds"], utc=False)
    df = df.sort_values("ds").reset_index(drop=True)
    # Ensure numeric for target
    df["y"] = pd.to_numeric(df["y"], errors="coerce")
    df = df.dropna(subset=["ds", "y"])  # drop rows that failed numeric conversion
    
    # Keep all columns (ds, y, and any feature columns)
    return df


def _aggregate_to_frequency(df: pd.DataFrame, freq: str) -> pd.DataFrame:
    """Aggregate daily data to weekly/monthly using appropriate aggregation for each column."""
    if df.empty:
        return df
    
    # Set ds as index for resampling
    df_indexed = df.set_index("ds")
    
    # Define aggregation strategy for each column
    agg_dict = {}
    for col in df_indexed.columns:
        if col == "y":
            agg_dict[col] = "sum"  # Sales/target should be summed
        else:
            # For feature columns, use mean for numeric, mode for categorical
            if pd.api.types.is_numeric_dtype(df_indexed[col]):
                agg_dict[col] = "mean"
            else:
                agg_dict[col] = lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else x.iloc[0]
    
    # Resample with appropriate aggregation
    aggregated = df_indexed.resample(freq).agg(agg_dict).fillna(0)
    
    # Reset index to get ds back as column
    result = aggregated.reset_index()
    
    if len(result) == 0:
        raise ValueError(f"No data after aggregating to {freq} frequency")
    
    return result


def _build_data_summary(df_raw: pd.DataFrame, df_aggregated: pd.DataFrame, feature_columns: List[str]) -> Dict[str, Any]:
    """Build data summary for PDF-compatible response."""
    date_range = f"{df_raw['ds'].min().strftime('%Y-%m-%d')} to {df_raw['ds'].max().strftime('%Y-%m-%d')}"
    
    # Simple data quality score (placeholder)
    data_quality_score = min(1.0, len(df_aggregated) / 50.0)  # More periods = better quality
    
    # Features used (trend and seasonality are always included)
    features_used = ["trend", "weekly_seasonality"]
    if feature_columns:
        features_used.extend(feature_columns)
    
    return {
        "input_rows": len(df_raw),
        "date_range": date_range,
        "data_quality_score": round(data_quality_score, 2),
        "features_used": features_used,
    }


def _convert_to_pdf_format(
    predictions: List[Dict[str, Any]], 
    model_info: Dict[str, Any],
    data_summary: Dict[str, Any],
    request_id: str,
    processing_time_ms: int
) -> Dict[str, Any]:
    """Convert standard response to PDF-compatible format."""
    
    # Convert predictions format
    pdf_predictions = []
    for pred in predictions:
        pdf_pred = {
            "date": pred["ds"],
            "predicted_value": pred["yhat"],
        }
        if "yhat_lower" in pred and pred["yhat_lower"] is not None:
            pdf_pred["confidence_lower"] = pred["yhat_lower"]
        if "yhat_upper" in pred and pred["yhat_upper"] is not None:
            pdf_pred["confidence_upper"] = pred["yhat_upper"]
        pdf_predictions.append(pdf_pred)
    
    # Convert model info
    model_name = model_info.get("name", "unknown")
    algorithm_name = {
        "prophet": "Prophet",
        "xgboost": "XGBoost",
        "lstm": "LSTM",
    }.get(model_name, model_name.title())
    
    pdf_model_info = {
        "algorithm": algorithm_name,
        "accuracy_score_mape": 0.08,  # Placeholder MAPE score
    }
    
    return {
        "success": True,
        "request_id": request_id,
        "processing_time_ms": processing_time_ms,
        "data_summary": data_summary,
        "predictions": pdf_predictions,
        "model_info": pdf_model_info,
    }


@app.route("/api/v1/predict", methods=["POST"])
def predict() -> Any:
    start_time = time.perf_counter()
    request_id = f"pred-{uuid.uuid4()}"
    
    # Authentication check
    auth_error = _validate_auth()
    if auth_error:
        return auth_error
    
    try:
        payload = request.get_json(force=True, silent=False)
    except Exception as exc:
        return (
            jsonify({
                "success": False,
                "request_id": request_id,
                "error": f"Invalid JSON: {exc}",
            }),
            400,
        )

    # Map flexible columns to ds/y before validation of types
    feature_columns = payload.get("feature_columns", [])
    mapped_data, map_error = _map_to_ds_y(payload.get("data", []), feature_columns)
    if map_error:
        return (
            jsonify({
                "success": False,
                "request_id": request_id,
                "error": map_error,
            }),
            400,
        )
    payload["data"] = mapped_data  # mutate for downstream

    error = _validate_request(payload)
    if error:
        return (
            jsonify({
                "success": False,
                "request_id": request_id,
                "error": error,
            }),
            400,
        )

    model_name = str(payload.get("model", "prophet")).lower()
    model_params = payload.get("model_params", {}) or {}
    confidence_interval = bool(payload.get("confidence_interval", False))
    response_schema = str(payload.get("response_schema", "standard")).lower()

    horizon = int(payload["prediction_period"])
    freq_alias = str(payload["prediction_frequency"]).lower()
    pandas_freq = FREQ_MAP[freq_alias]

    try:
        df_raw = _prepare_dataframe(payload["data"])
        # Outlier cleaning on raw data (daily level)
        df_clean = detect_and_clean_outliers(df_raw)
        
        # Aggregate to target frequency (weekly/monthly)
        df_aggregated = _aggregate_to_frequency(df_clean, pandas_freq)
        
        # Check data sufficiency after aggregation
        sufficiency_error = _validate_data_sufficiency(df_aggregated, pandas_freq)
        if sufficiency_error:
            return sufficiency_error
        
        # Normalization (return also metadata for inverse transform)
        df_norm, norm_meta = normalize(df_aggregated)

        # Choose model implementation
        ModelClass = get_model(model_name)
        model = ModelClass()

        # Prophet typically works best with raw scale; others may prefer normalized
        df_for_model = df_aggregated if model_name == "prophet" else df_norm

        result = model.predict(
            df=df_for_model,
            horizon=horizon,
            freq=pandas_freq,
            confidence_interval=confidence_interval,
            model_params=model_params,
            feature_columns=feature_columns,
        )

        # Standardize result structure
        yhat = result.get("yhat", [])
        yhat_lower = result.get("yhat_lower")
        yhat_upper = result.get("yhat_upper")
        future_dates = result.get("ds")

        # Inverse normalization if we fed normalized data
        if model_name != "prophet":
            mean_val = norm_meta.get("mean")
            std_val = norm_meta.get("std")
            if std_val and std_val != 0:
                yhat = [(val * std_val) + mean_val for val in yhat]
                if yhat_lower is not None:
                    yhat_lower = [(val * std_val) + mean_val for val in yhat_lower]
                if yhat_upper is not None:
                    yhat_upper = [(val * std_val) + mean_val for val in yhat_upper]

        # Build predictions list of dicts
        predictions = []
        for i, val in enumerate(yhat):
            item: Dict[str, Any] = {
                "ds": pd.to_datetime(future_dates[i]).isoformat() if future_dates is not None else None,
                "yhat": float(val) if val is not None and not pd.isna(val) else None,
            }
            if confidence_interval:
                item["yhat_lower"] = (
                    float(yhat_lower[i]) if yhat_lower is not None and not pd.isna(yhat_lower[i]) else None
                )
                item["yhat_upper"] = (
                    float(yhat_upper[i]) if yhat_upper is not None and not pd.isna(yhat_upper[i]) else None
                )
            predictions.append(item)

        processing_time_ms = int((time.perf_counter() - start_time) * 1000)
        
        # Build response based on schema preference
        if response_schema == "pdf_compatible":
            data_summary = _build_data_summary(df_raw, df_aggregated, feature_columns)
            response_body = _convert_to_pdf_format(
                predictions=predictions,
                model_info=result.get("model_info", {"name": model_name}),
                data_summary=data_summary,
                request_id=request_id,
                processing_time_ms=processing_time_ms,
            )
        else:
            # Standard format
            response_body = {
                "success": True,
                "request_id": request_id,
                "processing_time_ms": processing_time_ms,
                "predictions": predictions,
                "model_info": result.get("model_info", {"name": model_name}),
            }
        
        return jsonify(response_body), 200

    except Exception as exc:
        processing_time_ms = int((time.perf_counter() - start_time) * 1000)
        return (
            jsonify({
                "success": False,
                "request_id": request_id,
                "processing_time_ms": processing_time_ms,
                "error": f"Model error: {exc}",
            }),
            500,
        )


def create_app() -> Flask:
    return app


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=False)
