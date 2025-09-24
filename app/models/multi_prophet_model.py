from typing import Any, Dict, List, Optional
import warnings

import pandas as pd
import numpy as np

try:
    from prophet import Prophet
except Exception:  # pragma: no cover - allow import-time flexibility
    Prophet = None  # type: ignore

from .base import BaseModel


class MultiProductProphetModel(BaseModel):
    """Multi-product Facebook Prophet model for time series forecasting.
    
    This model is fast and easily explainable, making it an excellent baseline
    model for product-based time series. It can handle multiple products by
    training separate models or using hierarchical forecasting approaches.
    """
    
    def predict(
        self,
        df: pd.DataFrame,
        horizon: int,
        freq: str,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        if Prophet is None:
            raise RuntimeError("prophet is not installed")

        # Suppress Prophet's verbose logging
        warnings.filterwarnings('ignore')
        
        model_params = kwargs.get("model_params", {}) or {}
        confidence_interval: bool = bool(kwargs.get("confidence_interval", False))
        feature_columns = kwargs.get("feature_columns", []) or []
        product_column = kwargs.get("product_column", "product_id")
        multi_product_strategy = model_params.get("strategy", "separate")  # "separate", "pooled", "hierarchical"
        
        # Check if this is multi-product data
        is_multi_product = product_column in df.columns and df[product_column].nunique() > 1
        
        if is_multi_product:
            return self._predict_multi_product(
                df, horizon, freq, product_column, multi_product_strategy,
                model_params, confidence_interval, feature_columns
            )
        else:
            return self._predict_single_product(
                df, horizon, freq, model_params, confidence_interval, feature_columns
            )
    
    def _predict_multi_product(
        self,
        df: pd.DataFrame,
        horizon: int,
        freq: str,
        product_column: str,
        strategy: str,
        model_params: Dict[str, Any],
        confidence_interval: bool,
        feature_columns: List[str],
    ) -> Dict[str, Any]:
        """Handle multi-product forecasting with different strategies."""
        
        if strategy == "separate":
            return self._separate_models_strategy(
                df, horizon, freq, product_column, model_params, 
                confidence_interval, feature_columns
            )
        elif strategy == "pooled":
            return self._pooled_model_strategy(
                df, horizon, freq, product_column, model_params,
                confidence_interval, feature_columns
            )
        elif strategy == "hierarchical":
            return self._hierarchical_strategy(
                df, horizon, freq, product_column, model_params,
                confidence_interval, feature_columns
            )
        else:
            raise ValueError(f"Unknown multi-product strategy: {strategy}")
    
    def _separate_models_strategy(
        self,
        df: pd.DataFrame,
        horizon: int,
        freq: str,
        product_column: str,
        model_params: Dict[str, Any],
        confidence_interval: bool,
        feature_columns: List[str],
    ) -> Dict[str, Any]:
        """Train separate Prophet models for each product."""
        
        products = df[product_column].unique()
        all_forecasts = []
        model_infos = []
        
        for product in products:
            product_df = df[df[product_column] == product].copy()
            
            # Skip products with insufficient data
            if len(product_df) < 10:
                continue
            
            try:
                # Create Prophet model for this product
                m = Prophet(**model_params)
                
                # Add extra regressors
                for col in feature_columns:
                    if col in product_df.columns:
                        m.add_regressor(col)
                
                # Prepare training data
                fit_df = product_df[["ds", "y"] + [col for col in feature_columns if col in product_df.columns]]
                m.fit(fit_df)
                
                # Create future dataframe
                future = m.make_future_dataframe(periods=horizon, freq=freq, include_history=False)
                
                # Add feature values for future predictions
                for col in feature_columns:
                    if col in product_df.columns:
                        last_value = product_df[col].iloc[-1] if not product_df.empty else 0
                        future[col] = last_value
                
                forecast = m.predict(future)
                
                # Add product information to forecast
                forecast_dict = {
                    "product_id": product,
                    "ds": forecast["ds"].tolist(),
                    "yhat": forecast["yhat"].tolist(),
                }
                
                if confidence_interval and "yhat_lower" in forecast.columns:
                    forecast_dict["yhat_lower"] = forecast["yhat_lower"].tolist()
                    forecast_dict["yhat_upper"] = forecast["yhat_upper"].tolist()
                
                all_forecasts.append(forecast_dict)
                model_infos.append({
                    "product_id": product,
                    "model_type": "prophet_separate",
                    "data_points": len(product_df),
                    "features_used": feature_columns,
                })
                
            except Exception as e:
                print(f"Warning: Failed to forecast for product {product}: {str(e)}")
                continue
        
        return {
            "forecasts": all_forecasts,
            "model_info": {
                "name": "multi_product_prophet_separate",
                "strategy": "separate",
                "products_forecasted": len(all_forecasts),
                "individual_models": model_infos,
            },
        }
    
    def _pooled_model_strategy(
        self,
        df: pd.DataFrame,
        horizon: int,
        freq: str,
        product_column: str,
        model_params: Dict[str, Any],
        confidence_interval: bool,
        feature_columns: List[str],
    ) -> Dict[str, Any]:
        """Train a single Prophet model on pooled data with product as regressor."""
        
        try:
            # Create Prophet model
            m = Prophet(**model_params)
            
            # Add product as categorical regressor
            m.add_regressor(product_column)
            
            # Add other regressors
            for col in feature_columns:
                if col in df.columns:
                    m.add_regressor(col)
            
            # Prepare training data
            train_columns = ["ds", "y", product_column] + [col for col in feature_columns if col in df.columns]
            fit_df = df[train_columns].copy()
            
            # Encode product column numerically for Prophet
            product_mapping = {prod: i for i, prod in enumerate(df[product_column].unique())}
            fit_df[product_column] = fit_df[product_column].map(product_mapping)
            
            m.fit(fit_df)
            
            # Generate forecasts for each product
            products = df[product_column].unique()
            all_forecasts = []
            
            for product in products:
                future = m.make_future_dataframe(periods=horizon, freq=freq, include_history=False)
                future[product_column] = product_mapping[product]
                
                # Add feature values
                for col in feature_columns:
                    if col in df.columns:
                        product_df = df[df[product_column] == product]
                        last_value = product_df[col].iloc[-1] if not product_df.empty else 0
                        future[col] = last_value
                
                forecast = m.predict(future)
                
                forecast_dict = {
                    "product_id": product,
                    "ds": forecast["ds"].tolist(),
                    "yhat": forecast["yhat"].tolist(),
                }
                
                if confidence_interval and "yhat_lower" in forecast.columns:
                    forecast_dict["yhat_lower"] = forecast["yhat_lower"].tolist()
                    forecast_dict["yhat_upper"] = forecast["yhat_upper"].tolist()
                
                all_forecasts.append(forecast_dict)
            
            return {
                "forecasts": all_forecasts,
                "model_info": {
                    "name": "multi_product_prophet_pooled",
                    "strategy": "pooled",
                    "products_forecasted": len(all_forecasts),
                    "features_used": feature_columns + [product_column],
                },
            }
            
        except Exception as e:
            raise RuntimeError(f"Pooled Prophet model failed: {str(e)}")
    
    def _hierarchical_strategy(
        self,
        df: pd.DataFrame,
        horizon: int,
        freq: str,
        product_column: str,
        model_params: Dict[str, Any],
        confidence_interval: bool,
        feature_columns: List[str],
    ) -> Dict[str, Any]:
        """Hierarchical forecasting: total first, then proportions."""
        
        try:
            # Step 1: Forecast total sales across all products
            total_df = df.groupby("ds")["y"].sum().reset_index()
            
            m_total = Prophet(**model_params)
            m_total.fit(total_df)
            
            future_total = m_total.make_future_dataframe(periods=horizon, freq=freq, include_history=False)
            forecast_total = m_total.predict(future_total)
            
            # Step 2: Calculate historical proportions for each product
            historical_proportions = {}
            products = df[product_column].unique()
            
            for product in products:
                product_df = df[df[product_column] == product]
                product_totals = product_df.groupby("ds")["y"].sum()
                total_sales = df.groupby("ds")["y"].sum()
                
                # Calculate average proportion (handle division by zero)
                proportions = product_totals / total_sales.reindex(product_totals.index)
                proportions = proportions.fillna(0)
                avg_proportion = proportions.mean()
                
                historical_proportions[product] = max(avg_proportion, 0.001)  # Minimum 0.1%
            
            # Normalize proportions to sum to 1
            total_proportion = sum(historical_proportions.values())
            if total_proportion > 0:
                for product in historical_proportions:
                    historical_proportions[product] /= total_proportion
            
            # Step 3: Apply proportions to total forecast
            all_forecasts = []
            
            for product in products:
                proportion = historical_proportions.get(product, 0)
                product_forecast = forecast_total["yhat"] * proportion
                
                forecast_dict = {
                    "product_id": product,
                    "ds": forecast_total["ds"].tolist(),
                    "yhat": product_forecast.tolist(),
                    "proportion": proportion,
                }
                
                if confidence_interval:
                    forecast_dict["yhat_lower"] = (forecast_total["yhat_lower"] * proportion).tolist()
                    forecast_dict["yhat_upper"] = (forecast_total["yhat_upper"] * proportion).tolist()
                
                all_forecasts.append(forecast_dict)
            
            return {
                "forecasts": all_forecasts,
                "total_forecast": {
                    "ds": forecast_total["ds"].tolist(),
                    "yhat": forecast_total["yhat"].tolist(),
                },
                "model_info": {
                    "name": "multi_product_prophet_hierarchical",
                    "strategy": "hierarchical",
                    "products_forecasted": len(all_forecasts),
                    "historical_proportions": historical_proportions,
                },
            }
            
        except Exception as e:
            raise RuntimeError(f"Hierarchical Prophet model failed: {str(e)}")
    
    def _predict_single_product(
        self,
        df: pd.DataFrame,
        horizon: int,
        freq: str,
        model_params: Dict[str, Any],
        confidence_interval: bool,
        feature_columns: List[str],
    ) -> Dict[str, Any]:
        """Handle single product forecasting (fallback to original Prophet)."""
        
        m = Prophet(**model_params)
        
        # Add extra regressors
        for col in feature_columns:
            if col in df.columns:
                m.add_regressor(col)
        
        # Fit model
        fit_df = df[["ds", "y"] + [col for col in feature_columns if col in df.columns]]
        m.fit(fit_df)
        
        # Create future dataframe
        future = m.make_future_dataframe(periods=horizon, freq=freq, include_history=False)
        
        # Add feature values
        for col in feature_columns:
            if col in df.columns:
                last_value = df[col].iloc[-1] if not df.empty else 0
                future[col] = last_value
        
        forecast = m.predict(future)
        
        result = {
            "ds": forecast["ds"].tolist(),
            "yhat": forecast["yhat"].tolist(),
            "model_info": {
                "name": "prophet_single",
                "features_used": feature_columns
            },
        }
        
        if confidence_interval and "yhat_lower" in forecast.columns:
            result["yhat_lower"] = forecast["yhat_lower"].tolist()
            result["yhat_upper"] = forecast["yhat_upper"].tolist()
        
        return result
