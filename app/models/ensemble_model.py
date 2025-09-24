from typing import Any, Dict, List
import warnings

import numpy as np
import pandas as pd

try:
    from prophet import Prophet
except Exception:  # pragma: no cover
    Prophet = None

try:
    from xgboost import XGBRegressor
except Exception:  # pragma: no cover
    XGBRegressor = None

from .base import BaseModel


class EnsembleModel(BaseModel):
    """Ensemble model combining Prophet and XGBoost predictions.
    
    Uses Prophet for trend and seasonality, XGBoost for residual patterns.
    This combination often provides better accuracy than individual models.
    """

    def __init__(self):
        self.prophet_model = None
        self.xgboost_model = None
        self.prophet_weight = 0.7  # Default weight for Prophet
        self.xgboost_weight = 0.3  # Default weight for XGBoost

    def _check_dependencies(self):
        """Check if required libraries are available."""
        if Prophet is None:
            raise RuntimeError("prophet is not installed")
        if XGBRegressor is None:
            raise RuntimeError("xgboost is not installed")

    def _build_supervised_features(self, y: np.ndarray, features: np.ndarray = None, max_lag: int = 7) -> Dict[str, np.ndarray]:
        """Build supervised learning features for XGBoost."""
        X_list, target_list = [], []
        for t in range(max_lag, len(y)):
            # Lag features
            lag_features = y[t - max_lag : t]
            
            # Add external features if provided
            if features is not None:
                external_features = features[t]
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
        self._check_dependencies()
        
        # Get parameters
        model_params = kwargs.get("model_params", {}) or {}
        confidence_interval = bool(kwargs.get("confidence_interval", False))
        feature_columns = kwargs.get("feature_columns", []) or []
        
        # Ensemble weights
        self.prophet_weight = model_params.get("prophet_weight", 0.7)
        self.xgboost_weight = model_params.get("xgboost_weight", 0.3)
        
        # Ensure weights sum to 1
        total_weight = self.prophet_weight + self.xgboost_weight
        self.prophet_weight /= total_weight
        self.xgboost_weight /= total_weight
        
        # Prepare data
        y_series = df["y"].astype(float).to_numpy()
        if len(y_series) < 30:
            raise ValueError("Ensemble model requires at least 30 data points")
        
        # === PROPHET COMPONENT ===
        # Prepare Prophet data
        prophet_df = df[["ds", "y"]].copy()
        
        # Add regressors if feature columns are provided
        prophet_model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=True,
            daily_seasonality=False,
            **model_params.get("prophet_params", {})
        )
        
        # Add extra regressors
        for col in feature_columns:
            if col in df.columns:
                prophet_model.add_regressor(col)
                prophet_df[col] = df[col]
        
        # Suppress Prophet warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            prophet_model.fit(prophet_df)
        
        # Create future dataframe for Prophet
        future_prophet = prophet_model.make_future_dataframe(periods=horizon, freq=freq, include_history=False)
        
        # Add feature values for future predictions
        for col in feature_columns:
            if col in df.columns:
                last_value = df[col].iloc[-1] if not df.empty else 0
                future_prophet[col] = last_value
        
        # Get Prophet predictions
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            prophet_forecast = prophet_model.predict(future_prophet)
        
        prophet_predictions = prophet_forecast["yhat"].tolist()
        prophet_lower = prophet_forecast.get("yhat_lower", [None] * horizon).tolist()
        prophet_upper = prophet_forecast.get("yhat_upper", [None] * horizon).tolist()
        
        # === XGBOOST COMPONENT ===
        # Prepare feature matrix
        features_matrix = None
        if feature_columns:
            available_features = [col for col in feature_columns if col in df.columns]
            if available_features:
                features_matrix = df[available_features].astype(float).to_numpy()
        
        # Build supervised learning dataset
        max_lag = min(14, max(3, len(y_series) // 10))
        supervised = self._build_supervised_features(y_series, features_matrix, max_lag=max_lag)
        X, y = supervised["X"], supervised["y"]
        
        # Train XGBoost
        xgb_params = {
            "n_estimators": 200,
            "max_depth": 4,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": 42,
            "n_jobs": 1,
        }
        xgb_params.update(model_params.get("xgboost_params", {}))
        
        xgboost_model = XGBRegressor(**xgb_params)
        xgboost_model.fit(X, y)
        
        # Generate XGBoost predictions
        last_window = y_series[-max_lag:].copy()
        xgb_predictions = []
        
        # Get last feature values
        last_features = None
        if features_matrix is not None:
            last_features = features_matrix[-1]
        
        for _ in range(horizon):
            # Prepare input
            if last_features is not None:
                x_input = np.concatenate([last_window, last_features]).reshape(1, -1)
            else:
                x_input = last_window.reshape(1, -1)
            
            pred = float(xgboost_model.predict(x_input)[0])
            xgb_predictions.append(pred)
            
            # Update window
            last_window = np.roll(last_window, -1)
            last_window[-1] = pred
        
        # === ENSEMBLE COMBINATION ===
        # Weighted average of predictions
        ensemble_predictions = [
            self.prophet_weight * p_pred + self.xgboost_weight * x_pred
            for p_pred, x_pred in zip(prophet_predictions, xgb_predictions)
        ]
        
        # Generate future dates
        last_ds = pd.to_datetime(df["ds"].iloc[-1])
        future_index = pd.date_range(last_ds, periods=horizon + 1, freq=freq, inclusive="right")
        
        # Prepare result
        result = {
            "ds": future_index.tolist(),
            "yhat": ensemble_predictions,
            "model_info": {
                "name": "ensemble",
                "algorithm": "Ensemble (Prophet+XGBoost)",
                "features_used": feature_columns,
                "prophet_weight": self.prophet_weight,
                "xgboost_weight": self.xgboost_weight,
                "components": {
                    "prophet_predictions": prophet_predictions,
                    "xgboost_predictions": xgb_predictions
                }
            },
        }
        
        # Add confidence intervals if requested
        if confidence_interval:
            # Combine confidence intervals from both models
            # Use Prophet's confidence intervals as base, adjusted by ensemble weights
            if all(x is not None for x in prophet_lower) and all(x is not None for x in prophet_upper):
                # Calculate ensemble confidence intervals
                prophet_std = [(upper - lower) / 3.92 for lower, upper in zip(prophet_lower, prophet_upper)]  # 95% CI to std
                
                ensemble_lower = []
                ensemble_upper = []
                
                for i, (ens_pred, p_std) in enumerate(zip(ensemble_predictions, prophet_std)):
                    # Estimate ensemble uncertainty
                    model_disagreement = abs(prophet_predictions[i] - xgb_predictions[i])
                    total_uncertainty = p_std + 0.1 * model_disagreement  # Add model disagreement as uncertainty
                    
                    ensemble_lower.append(ens_pred - 1.96 * total_uncertainty)
                    ensemble_upper.append(ens_pred + 1.96 * total_uncertainty)
                
                result["yhat_lower"] = ensemble_lower
                result["yhat_upper"] = ensemble_upper
        
        return result

