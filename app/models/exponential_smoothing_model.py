from typing import Any, Dict, List
import warnings

import pandas as pd
import numpy as np

try:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    from statsmodels.tsa.exponential_smoothing.ets import ETSModel
except Exception:  # pragma: no cover - allow import-time flexibility
    ExponentialSmoothing = None  # type: ignore
    ETSModel = None  # type: ignore

from .base import BaseModel


class ExponentialSmoothingModel(BaseModel):
    """Exponential Smoothing (Holt-Winters) model for time series forecasting.
    
    This model is particularly effective when seasonal fluctuations are prominent.
    It can handle trend and seasonality patterns effectively.
    """
    
    def predict(
        self,
        df: pd.DataFrame,
        horizon: int,
        freq: str,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        if ExponentialSmoothing is None:
            raise RuntimeError("statsmodels is not installed")

        # Suppress warnings for cleaner output
        warnings.filterwarnings('ignore')
        
        model_params = kwargs.get("model_params", {}) or {}
        confidence_interval: bool = bool(kwargs.get("confidence_interval", False))
        
        # Extract time series data
        y = df["y"].values
        dates = pd.to_datetime(df["ds"])
        
        # Model configuration
        trend = model_params.get("trend", "add")  # None, "add", "mul"
        seasonal = model_params.get("seasonal", "add")  # None, "add", "mul"
        seasonal_periods = model_params.get("seasonal_periods", self._detect_seasonal_periods(y, dates))
        damped_trend = model_params.get("damped_trend", False)
        
        # Auto-detect parameters if not specified
        if model_params.get("auto_detect", True):
            trend, seasonal = self._auto_detect_components(y, seasonal_periods)
        
        try:
            # Create and fit the model
            model = ExponentialSmoothing(
                y,
                trend=trend,
                seasonal=seasonal,
                seasonal_periods=seasonal_periods,
                damped_trend=damped_trend,
                initialization_method="estimated"
            )
            
            fitted_model = model.fit(optimized=True, use_brute=True)
            
            # Generate forecasts
            if confidence_interval:
                forecast_result = fitted_model.forecast(steps=horizon)
                # Get prediction intervals (approximate)
                forecast_se = fitted_model.fittedvalues.std()
                yhat_lower = (forecast_result - 1.96 * forecast_se).tolist()
                yhat_upper = (forecast_result + 1.96 * forecast_se).tolist()
            else:
                forecast_result = fitted_model.forecast(steps=horizon)
            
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
                    "name": "exponential_smoothing",
                    "trend": trend,
                    "seasonal": seasonal,
                    "seasonal_periods": seasonal_periods,
                    "damped_trend": damped_trend,
                    "aic": fitted_model.aic if hasattr(fitted_model, 'aic') else None,
                },
            }
            
            if confidence_interval:
                result["yhat_lower"] = yhat_lower
                result["yhat_upper"] = yhat_upper
            
            return result
            
        except Exception as e:
            # Fallback to simple exponential smoothing
            try:
                model = ExponentialSmoothing(
                    y,
                    trend=None,
                    seasonal=None,
                    initialization_method="estimated"
                )
                fitted_model = model.fit(optimized=True)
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
                        "name": "exponential_smoothing_fallback",
                        "trend": None,
                        "seasonal": None,
                        "error": str(e),
                    },
                }
            except Exception as fallback_error:
                raise RuntimeError(f"Exponential Smoothing model failed: {str(e)}. Fallback also failed: {str(fallback_error)}")
    
    def _detect_seasonal_periods(self, y: np.ndarray, dates: pd.Series) -> int:
        """Detect seasonal periods based on data frequency and patterns."""
        try:
            freq = pd.infer_freq(dates)
            if freq:
                if 'D' in freq:  # Daily data
                    return 7  # Weekly seasonality
                elif 'W' in freq:  # Weekly data
                    return 52  # Yearly seasonality
                elif 'M' in freq:  # Monthly data
                    return 12  # Yearly seasonality
                elif 'Q' in freq:  # Quarterly data
                    return 4  # Yearly seasonality
            
            # Default fallback based on data length
            n = len(y)
            if n >= 24:
                return 12  # Monthly/yearly pattern
            elif n >= 14:
                return 7   # Weekly pattern
            else:
                return None  # No seasonality for short series
                
        except Exception:
            return 12  # Default to monthly seasonality
    
    def _auto_detect_components(self, y: np.ndarray, seasonal_periods: int) -> tuple:
        """Auto-detect trend and seasonal components."""
        try:
            n = len(y)
            
            # Check for trend
            if n >= 10:
                # Simple trend detection using linear regression slope
                x = np.arange(n)
                slope = np.polyfit(x, y, 1)[0]
                has_trend = abs(slope) > np.std(y) * 0.1
            else:
                has_trend = False
            
            # Check for seasonality
            has_seasonality = False
            if seasonal_periods and n >= 2 * seasonal_periods:
                # Simple seasonality detection
                try:
                    # Calculate coefficient of variation for seasonal periods
                    seasonal_means = []
                    for i in range(seasonal_periods):
                        seasonal_data = y[i::seasonal_periods]
                        if len(seasonal_data) > 1:
                            seasonal_means.append(np.mean(seasonal_data))
                    
                    if len(seasonal_means) >= 2:
                        seasonal_cv = np.std(seasonal_means) / np.mean(seasonal_means)
                        has_seasonality = seasonal_cv > 0.1
                except Exception:
                    has_seasonality = False
            
            # Determine components
            trend = "add" if has_trend else None
            seasonal = "add" if has_seasonality else None
            
            return trend, seasonal
            
        except Exception:
            return None, None  # Conservative fallback
    
    def _infer_freq(self, dates: pd.Series) -> str:
        """Infer frequency from date series."""
        try:
            freq = pd.infer_freq(dates)
            return freq if freq else "D"  # Default to daily
        except Exception:
            return "D"
