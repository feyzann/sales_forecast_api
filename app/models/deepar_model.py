from typing import Any, Dict, List, Optional, Tuple
import warnings

import pandas as pd
import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import Dataset, DataLoader
    from sklearn.preprocessing import StandardScaler
except Exception:  # pragma: no cover - allow import-time flexibility
    torch = None  # type: ignore
    nn = None  # type: ignore
    optim = None  # type: ignore
    Dataset = None  # type: ignore
    DataLoader = None  # type: ignore
    StandardScaler = None  # type: ignore

from .base import BaseModel


class TimeSeriesDataset(Dataset):
    """Dataset class for DeepAR model training."""
    
    def __init__(self, sequences: np.ndarray, targets: np.ndarray, context_length: int):
        self.sequences = sequences
        self.targets = targets
        self.context_length = context_length
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        return {
            'sequence': torch.FloatTensor(self.sequences[idx]),
            'target': torch.FloatTensor(self.targets[idx])
        }


class DeepARNet(nn.Module):
    """DeepAR neural network implementation."""
    
    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
        context_length: int = 30,
    ):
        super(DeepARNet, self).__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.context_length = context_length
        
        # LSTM encoder
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        
        # Output layers for distribution parameters
        self.mu_layer = nn.Linear(hidden_size, 1)  # Mean
        self.sigma_layer = nn.Linear(hidden_size, 1)  # Standard deviation
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        # x shape: (batch_size, sequence_length, input_size)
        lstm_out, (hidden, cell) = self.lstm(x)
        
        # Use the last output for prediction
        last_output = lstm_out[:, -1, :]  # (batch_size, hidden_size)
        last_output = self.dropout(last_output)
        
        # Predict distribution parameters
        mu = self.mu_layer(last_output)  # Mean
        sigma = torch.exp(self.sigma_layer(last_output))  # Ensure positive std
        
        return mu, sigma


class DeepARModel(BaseModel):
    """DeepAR model for multi-product time series forecasting.
    
    DeepAR can model multiple product series simultaneously and learns
    shared seasonality and trend patterns across products. It's particularly
    effective for scenarios with many related time series.
    """
    
    def predict(
        self,
        df: pd.DataFrame,
        horizon: int,
        freq: str,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        if torch is None:
            raise RuntimeError("PyTorch is not installed")
        
        model_params = kwargs.get("model_params", {}) or {}
        confidence_interval: bool = bool(kwargs.get("confidence_interval", False))
        product_column = kwargs.get("product_column", "product_id")
        feature_columns = kwargs.get("feature_columns", []) or []
        
        # Model hyperparameters
        context_length = model_params.get("context_length", 30)
        hidden_size = model_params.get("hidden_size", 64)
        num_layers = model_params.get("num_layers", 2)
        dropout = model_params.get("dropout", 0.1)
        epochs = model_params.get("epochs", 50)
        batch_size = model_params.get("batch_size", 32)
        learning_rate = model_params.get("learning_rate", 0.001)
        
        # Check if this is multi-product data
        is_multi_product = product_column in df.columns and df[product_column].nunique() > 1
        
        try:
            if is_multi_product:
                return self._predict_multi_product(
                    df, horizon, freq, product_column, feature_columns,
                    context_length, hidden_size, num_layers, dropout,
                    epochs, batch_size, learning_rate, confidence_interval
                )
            else:
                return self._predict_single_product(
                    df, horizon, freq, feature_columns,
                    context_length, hidden_size, num_layers, dropout,
                    epochs, batch_size, learning_rate, confidence_interval
                )
        except Exception as e:
            raise RuntimeError(f"DeepAR model failed: {str(e)}")
    
    def _predict_multi_product(
        self,
        df: pd.DataFrame,
        horizon: int,
        freq: str,
        product_column: str,
        feature_columns: List[str],
        context_length: int,
        hidden_size: int,
        num_layers: int,
        dropout: float,
        epochs: int,
        batch_size: int,
        learning_rate: float,
        confidence_interval: bool,
    ) -> Dict[str, Any]:
        """Multi-product DeepAR forecasting."""
        
        # Prepare multi-product data
        products = df[product_column].unique()
        all_sequences = []
        all_targets = []
        product_scalers = {}
        product_info = {}
        
        # Process each product's time series
        for product in products:
            product_df = df[df[product_column] == product].sort_values('ds')
            
            if len(product_df) < context_length + horizon:
                continue  # Skip products with insufficient data
            
            # Scale the target variable
            scaler = StandardScaler()
            y_scaled = scaler.fit_transform(product_df[['y']]).flatten()
            product_scalers[product] = scaler
            
            # Create sequences
            sequences, targets = self._create_sequences(
                y_scaled, context_length, horizon
            )
            
            all_sequences.extend(sequences)
            all_targets.extend(targets)
            
            product_info[product] = {
                'data_points': len(product_df),
                'sequences_created': len(sequences)
            }
        
        if len(all_sequences) == 0:
            raise ValueError("No products have sufficient data for training")
        
        # Convert to numpy arrays
        X = np.array(all_sequences)
        y = np.array(all_targets)
        
        # Reshape for LSTM input (add feature dimension)
        X = X.reshape(X.shape[0], X.shape[1], 1)
        
        # Create dataset and dataloader
        dataset = TimeSeriesDataset(X, y, context_length)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        # Initialize model
        model = DeepARNet(
            input_size=1,  # Only using target variable for now
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            context_length=context_length
        )
        
        # Train the model
        model = self._train_model(model, dataloader, epochs, learning_rate)
        
        # Generate forecasts for each product
        all_forecasts = []
        
        for product in products:
            if product not in product_scalers:
                continue
            
            product_df = df[df[product_column] == product].sort_values('ds')
            scaler = product_scalers[product]
            
            # Get the last context_length points
            last_sequence = scaler.transform(
                product_df[['y']].tail(context_length)
            ).flatten()
            
            # Generate forecast
            forecast, forecast_lower, forecast_upper = self._generate_forecast(
                model, last_sequence, horizon, scaler, confidence_interval
            )
            
            # Generate future dates
            last_date = pd.to_datetime(product_df['ds'].iloc[-1])
            future_dates = pd.date_range(
                start=last_date + pd.Timedelta(days=1),
                periods=horizon,
                freq=self._infer_freq(pd.to_datetime(product_df['ds']))
            )
            
            forecast_dict = {
                "product_id": product,
                "ds": future_dates.tolist(),
                "yhat": forecast.tolist(),
            }
            
            if confidence_interval:
                forecast_dict["yhat_lower"] = forecast_lower.tolist()
                forecast_dict["yhat_upper"] = forecast_upper.tolist()
            
            all_forecasts.append(forecast_dict)
        
        return {
            "forecasts": all_forecasts,
            "model_info": {
                "name": "deepar_multi_product",
                "products_forecasted": len(all_forecasts),
                "total_sequences_trained": len(all_sequences),
                "context_length": context_length,
                "hidden_size": hidden_size,
                "epochs_trained": epochs,
                "product_details": product_info,
            },
        }
    
    def _predict_single_product(
        self,
        df: pd.DataFrame,
        horizon: int,
        freq: str,
        feature_columns: List[str],
        context_length: int,
        hidden_size: int,
        num_layers: int,
        dropout: float,
        epochs: int,
        batch_size: int,
        learning_rate: float,
        confidence_interval: bool,
    ) -> Dict[str, Any]:
        """Single product DeepAR forecasting."""
        
        df_sorted = df.sort_values('ds')
        
        if len(df_sorted) < context_length + horizon:
            raise ValueError(f"Insufficient data. Need at least {context_length + horizon} points")
        
        # Scale the target variable
        scaler = StandardScaler()
        y_scaled = scaler.fit_transform(df_sorted[['y']]).flatten()
        
        # Create sequences
        sequences, targets = self._create_sequences(y_scaled, context_length, horizon)
        
        # Reshape for LSTM input
        X = np.array(sequences).reshape(len(sequences), context_length, 1)
        y = np.array(targets)
        
        # Create dataset and dataloader
        dataset = TimeSeriesDataset(X, y, context_length)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        # Initialize and train model
        model = DeepARNet(
            input_size=1,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            context_length=context_length
        )
        
        model = self._train_model(model, dataloader, epochs, learning_rate)
        
        # Generate forecast
        last_sequence = y_scaled[-context_length:]
        forecast, forecast_lower, forecast_upper = self._generate_forecast(
            model, last_sequence, horizon, scaler, confidence_interval
        )
        
        # Generate future dates
        last_date = pd.to_datetime(df_sorted['ds'].iloc[-1])
        future_dates = pd.date_range(
            start=last_date + pd.Timedelta(days=1),
            periods=horizon,
            freq=self._infer_freq(pd.to_datetime(df_sorted['ds']))
        )
        
        result = {
            "ds": future_dates.tolist(),
            "yhat": forecast.tolist(),
            "model_info": {
                "name": "deepar_single_product",
                "context_length": context_length,
                "hidden_size": hidden_size,
                "epochs_trained": epochs,
                "sequences_trained": len(sequences),
            },
        }
        
        if confidence_interval:
            result["yhat_lower"] = forecast_lower.tolist()
            result["yhat_upper"] = forecast_upper.tolist()
        
        return result
    
    def _create_sequences(self, data: np.ndarray, context_length: int, horizon: int) -> Tuple[List, List]:
        """Create sequences for training."""
        sequences = []
        targets = []
        
        for i in range(len(data) - context_length - horizon + 1):
            seq = data[i:i + context_length]
            target = data[i + context_length:i + context_length + horizon]
            sequences.append(seq)
            targets.append(target)
        
        return sequences, targets
    
    def _train_model(self, model: DeepARNet, dataloader: DataLoader, epochs: int, learning_rate: float) -> DeepARNet:
        """Train the DeepAR model."""
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        model.train()
        
        for epoch in range(epochs):
            epoch_loss = 0
            for batch in dataloader:
                optimizer.zero_grad()
                
                sequence = batch['sequence']
                target = batch['target']
                
                mu, sigma = model(sequence)
                
                # Negative log-likelihood loss (assuming Gaussian distribution)
                loss = torch.mean(
                    0.5 * torch.log(2 * np.pi * sigma**2) +
                    0.5 * ((target[:, 0:1] - mu)**2) / (sigma**2)
                )
                
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            
            if epoch % 10 == 0:
                avg_loss = epoch_loss / len(dataloader)
                # print(f"Epoch {epoch}, Average Loss: {avg_loss:.4f}")
        
        return model
    
    def _generate_forecast(
        self,
        model: DeepARNet,
        last_sequence: np.ndarray,
        horizon: int,
        scaler: StandardScaler,
        confidence_interval: bool,
        num_samples: int = 100,
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        """Generate probabilistic forecasts."""
        model.eval()
        
        with torch.no_grad():
            # Prepare input
            sequence_tensor = torch.FloatTensor(last_sequence).unsqueeze(0).unsqueeze(-1)
            
            # Generate samples
            forecasts = []
            
            for _ in range(num_samples):
                current_sequence = sequence_tensor.clone()
                forecast_sample = []
                
                for step in range(horizon):
                    mu, sigma = model(current_sequence)
                    
                    # Sample from the predicted distribution
                    sample = torch.normal(mu, sigma)
                    forecast_sample.append(sample.item())
                    
                    # Update sequence for next prediction (sliding window)
                    new_sequence = torch.cat([
                        current_sequence[:, 1:, :],
                        sample.unsqueeze(0).unsqueeze(-1)
                    ], dim=1)
                    current_sequence = new_sequence
                
                forecasts.append(forecast_sample)
            
            forecasts = np.array(forecasts)
            
            # Calculate statistics
            forecast_mean = np.mean(forecasts, axis=0)
            forecast_scaled = scaler.inverse_transform(forecast_mean.reshape(-1, 1)).flatten()
            
            if confidence_interval:
                forecast_lower = np.percentile(forecasts, 5, axis=0)
                forecast_upper = np.percentile(forecasts, 95, axis=0)
                
                forecast_lower_scaled = scaler.inverse_transform(forecast_lower.reshape(-1, 1)).flatten()
                forecast_upper_scaled = scaler.inverse_transform(forecast_upper.reshape(-1, 1)).flatten()
                
                return forecast_scaled, forecast_lower_scaled, forecast_upper_scaled
            else:
                return forecast_scaled, None, None
    
    def _infer_freq(self, dates: pd.Series) -> str:
        """Infer frequency from date series."""
        try:
            freq = pd.infer_freq(dates)
            return freq if freq else "D"
        except Exception:
            return "D"
