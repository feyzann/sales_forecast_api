from typing import Any, Dict, List
import warnings

import pandas as pd
import numpy as np

try:
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from statsmodels.tsa.stattools import adfuller
    from statsmodels.stats.diagnostic import acorr_ljungbox
except Exception:  # pragma: no cover - allow import-time flexibility
    ARIMA = None  # type: ignore
    SARIMAX = None  # type: ignore
    adfuller = None  # type: ignore
    acorr_ljungbox = None  # type: ignore

from .base import BaseModel


class ARIMAModel(BaseModel):
    """ARIMA/SARIMA model for time series forecasting.
    
    This model is particularly strong at capturing trends and seasonality,
    and works well for single product time series.
    """
    
    def predict(
        self,
        df: pd.DataFrame,
        horizon: int,
        freq: str,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        if ARIMA is None or SARIMAX is None:
            raise RuntimeError("statsmodels is not installed")

        # Suppress warnings for cleaner output
        warnings.filterwarnings('ignore')
        
        model_params = kwargs.get("model_params", {}) or {}
        confidence_interval: bool = bool(kwargs.get("confidence_interval", False))
        auto_arima: bool = bool(model_params.get("auto_arima", True))
        seasonal: bool = bool(model_params.get("seasonal", False))
        seasonal_periods = model_params.get("seasonal_periods", 12)
        
        # Extract time series data
        y = df["y"].values
        dates = pd.to_datetime(df["ds"])
        
        # Check for stationarity and suggest differencing
        if auto_arima:
            order, seasonal_order = self._auto_arima_order(y, seasonal, seasonal_periods)
        else:
            order = model_params.get("order", (1, 1, 1))
            seasonal_order = model_params.get("seasonal_order", (0, 0, 0, 0)) if seasonal else None
        
        try:
            # Fit ARIMA or SARIMA model
            if seasonal and seasonal_order:
                model = SARIMAX(
                    y,
                    order=order,
                    seasonal_order=seasonal_order,
                    enforce_stationarity=False,
                    enforce_invertibility=False
                )
                model_name = "sarima"
            else:
                model = ARIMA(y, order=order)
                model_name = "arima"
            
            fitted_model = model.fit(disp=False)
            
            # Generate forecasts
            forecast_result = fitted_model.forecast(steps=horizon)
            
            if confidence_interval:
                forecast_ci = fitted_model.get_forecast(steps=horizon).conf_int()
                yhat_lower = forecast_ci.iloc[:, 0].tolist()
                yhat_upper = forecast_ci.iloc[:, 1].tolist()
            
            # Generate future dates
            last_date = dates.iloc[-1]
            future_dates = pd.date_range(
                start=last_date + pd.Timedelta(days=1),
                periods=horizon,
                freq=self._infer_freq(dates)
            )
            
            result: Dict[str, Any] = {
                "ds": future_dates.tolist(),
                "yhat": forecast_result.tolist() if hasattr(forecast_result, 'tolist') else [float(x) for x in forecast_result],
                "model_info": {
                    "name": model_name,
                    "order": order,
                    "seasonal_order": seasonal_order if seasonal else None,
                    "aic": fitted_model.aic,
                    "bic": fitted_model.bic,
                },
            }
            
            if confidence_interval:
                result["yhat_lower"] = yhat_lower
                result["yhat_upper"] = yhat_upper
            
            return result
            
        except Exception as e:
            # Fallback to simple ARIMA(1,1,1) if auto selection fails
            try:
                model = ARIMA(y, order=(1, 1, 1))
                fitted_model = model.fit(disp=False)
                forecast_result = fitted_model.forecast(steps=horizon)
                
                last_date = dates.iloc[-1]
                future_dates = pd.date_range(
                    start=last_date + pd.Timedelta(days=1),
                    periods=horizon,
                    freq=self._infer_freq(dates)
                )
                
                return {
                    "ds": future_dates.tolist(),
                    "yhat": forecast_result.tolist() if hasattr(forecast_result, 'tolist') else [float(x) for x in forecast_result],
                    "model_info": {
                        "name": "arima_fallback",
                        "order": (1, 1, 1),
                        "error": str(e),
                    },
                }
            except Exception as fallback_error:
                raise RuntimeError(f"ARIMA model failed: {str(e)}. Fallback also failed: {str(fallback_error)}")
    
    def _auto_arima_order(self, y: np.ndarray, seasonal: bool, seasonal_periods: int) -> tuple:
        """Automatically determine ARIMA order using simple heuristics."""
        try:
            # Check stationarity
            adf_result = adfuller(y)
            is_stationary = adf_result[1] <= 0.05
            
            # Determine differencing
            d = 0 if is_stationary else 1
            
            # Simple order selection (can be improved with more sophisticated methods)
            p = 1  # AR order
            q = 1  # MA order
            
            if seasonal:
                # Simple seasonal order
                P = 1  # Seasonal AR
                D = 1  # Seasonal differencing
                Q = 1  # Seasonal MA
                seasonal_order = (P, D, Q, seasonal_periods)
            else:
                seasonal_order = None
            
            return (p, d, q), seasonal_order
            
        except Exception:
            # Default fallback
            return (1, 1, 1), (1, 1, 1, seasonal_periods) if seasonal else None
    
    def _infer_freq(self, dates: pd.Series) -> str:
        """Infer frequency from date series."""
        try:
            freq = pd.infer_freq(dates)
            return freq if freq else "D"  # Default to daily
        except Exception:
            return "D"
