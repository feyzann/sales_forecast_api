from typing import Any, Dict, List

import pandas as pd

try:
    from prophet import Prophet
except Exception:  # pragma: no cover - allow import-time flexibility
    Prophet = None  # type: ignore

from .base import BaseModel


class ProphetModel(BaseModel):
    def predict(
        self,
        df: pd.DataFrame,
        horizon: int,
        freq: str,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        if Prophet is None:
            raise RuntimeError("prophet is not installed")

        model_params = kwargs.get("model_params", {}) or {}
        confidence_interval: bool = bool(kwargs.get("confidence_interval", False))
        feature_columns = kwargs.get("feature_columns", []) or []

        m = Prophet(**model_params)
        
        # Add extra regressors if feature columns are provided
        for col in feature_columns:
            if col in df.columns:
                m.add_regressor(col)
        
        # Fit with all available columns (ds, y, and features)
        fit_df = df[["ds", "y"] + [col for col in feature_columns if col in df.columns]]
        m.fit(fit_df)

        # Create future dataframe
        future = m.make_future_dataframe(periods=horizon, freq=freq, include_history=False)
        
        # For future predictions, we need to provide feature values
        # For simplicity, use the last known values or zeros
        for col in feature_columns:
            if col in df.columns:
                # Use last known value for the feature
                last_value = df[col].iloc[-1] if not df.empty else 0
                future[col] = last_value
        
        forecast = m.predict(future)

        result: Dict[str, Any] = {
            "ds": forecast["ds"].tolist(),
            "yhat": forecast["yhat"].tolist(),
            "model_info": {"name": "prophet", "features_used": feature_columns},
        }
        if confidence_interval:
            if "yhat_lower" in forecast.columns and "yhat_upper" in forecast.columns:
                result["yhat_lower"] = forecast["yhat_lower"].tolist()
                result["yhat_upper"] = forecast["yhat_upper"].tolist()

        return result


