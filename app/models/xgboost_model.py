from typing import Any, Dict

import numpy as np
import pandas as pd

try:
    from xgboost import XGBRegressor
except Exception:  # pragma: no cover
    XGBRegressor = None  # type: ignore

from .base import BaseModel


class XGBoostModel(BaseModel):
    """Simple autoregressive-style regression using lag features.

    This is a lightweight, synchronous approach suitable for quick forecasts.
    """

    def _build_supervised(self, y: np.ndarray, features: np.ndarray = None, max_lag: int = 7) -> Dict[str, np.ndarray]:
        X_list, target_list = [], []
        for t in range(max_lag, len(y)):
            # Lag features from y
            lag_features = y[t - max_lag : t]
            
            # Add external features if provided
            if features is not None:
                external_features = features[t]  # Current period features
                x_row = np.concatenate([lag_features, external_features])
            else:
                x_row = lag_features
            
            X_list.append(x_row)
            target_list.append(y[t])
        return {"X": np.array(X_list), "y": np.array(target_list)}

    def predict(
        self,
        df: pd.DataFrame,
        horizon: int,
        freq: str,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        if XGBRegressor is None:
            raise RuntimeError("xgboost is not installed")

        model_params = {
            "n_estimators": 200,
            "max_depth": 4,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": 42,
            "n_jobs": 1,
        }
        user_params = kwargs.get("model_params", {}) or {}
        model_params.update(user_params)
        
        feature_columns = kwargs.get("feature_columns", []) or []

        y_series = df["y"].astype(float).to_numpy()
        if len(y_series) < 10:
            raise ValueError("Not enough history for XGBoostModel (min 10 points)")

        # Prepare feature matrix if feature columns are provided
        features_matrix = None
        if feature_columns:
            available_features = [col for col in feature_columns if col in df.columns]
            if available_features:
                features_matrix = df[available_features].astype(float).to_numpy()

        max_lag = int(min(14, max(3, len(y_series) // 10)))
        supervised = self._build_supervised(y_series, features_matrix, max_lag=max_lag)
        X, y = supervised["X"], supervised["y"]

        model = XGBRegressor(**model_params)
        model.fit(X, y)

        # Generate future predictions iteratively using last lags
        last_window = y_series[-max_lag:].copy()
        preds = []
        
        # Get last feature values for future predictions
        last_features = None
        if features_matrix is not None:
            last_features = features_matrix[-1]  # Use last known feature values
        
        for _ in range(horizon):
            # Prepare input: lag features + external features
            if last_features is not None:
                x_input = np.concatenate([last_window, last_features]).reshape(1, -1)
            else:
                x_input = last_window.reshape(1, -1)
            
            pred = float(model.predict(x_input)[0])
            preds.append(pred)
            last_window = np.roll(last_window, -1)
            last_window[-1] = pred

        # Build future dates
        last_ds = pd.to_datetime(df["ds"].iloc[-1])
        future_index = pd.date_range(last_ds, periods=horizon + 1, freq=freq, inclusive="right")

        return {
            "ds": future_index.tolist(),
            "yhat": preds,
            "model_info": {"name": "xgboost", "features_used": feature_columns},
        }


