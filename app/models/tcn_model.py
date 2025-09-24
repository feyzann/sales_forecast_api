from typing import Any, Dict, List, Optional, Tuple
import warnings

import pandas as pd
import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import Dataset, DataLoader
    from sklearn.preprocessing import StandardScaler, MinMaxScaler
    import torch.nn.functional as F
except Exception:  # pragma: no cover - allow import-time flexibility
    torch = None  # type: ignore
    nn = None  # type: ignore
    optim = None  # type: ignore
    Dataset = None  # type: ignore
    DataLoader = None  # type: ignore
    StandardScaler = None  # type: ignore
    MinMaxScaler = None  # type: ignore
    F = None  # type: ignore

from .base import BaseModel


class TemporalBlock(nn.Module):
    """Temporal Convolutional Block."""
    
    def __init__(
        self,
        n_inputs: int,
        n_outputs: int,
        kernel_size: int,
        stride: int,
        dilation: int,
        padding: int,
        dropout: float = 0.2
    ):
        super(TemporalBlock, self).__init__()
        
        self.conv1 = nn.utils.weight_norm(nn.Conv1d(
            n_inputs, n_outputs, kernel_size,
            stride=stride, padding=padding, dilation=dilation
        ))
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = nn.utils.weight_norm(nn.Conv1d(
            n_outputs, n_outputs, kernel_size,
            stride=stride, padding=padding, dilation=dilation
        ))
        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        self.net = nn.Sequential(
            self.conv1, self.chomp1, self.relu1, self.dropout1,
            self.conv2, self.chomp2, self.relu2, self.dropout2
        )
        
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ReLU()
        self.init_weights()

    def init_weights(self):
        """Initialize weights."""
        self.conv1.weight.data.normal_(0, 0.01)
        self.conv2.weight.data.normal_(0, 0.01)
        if self.downsample is not None:
            self.downsample.weight.data.normal_(0, 0.01)

    def forward(self, x):
        """Forward pass."""
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)


class Chomp1d(nn.Module):
    """Remove padding from the right side of the sequence."""
    
    def __init__(self, chomp_size):
        super(Chomp1d, self).__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :-self.chomp_size].contiguous()


class TemporalConvNet(nn.Module):
    """Temporal Convolutional Network."""
    
    def __init__(
        self,
        num_inputs: int,
        num_channels: List[int],
        kernel_size: int = 2,
        dropout: float = 0.2
    ):
        super(TemporalConvNet, self).__init__()
        
        layers = []
        num_levels = len(num_channels)
        
        for i in range(num_levels):
            dilation_size = 2 ** i
            in_channels = num_inputs if i == 0 else num_channels[i-1]
            out_channels = num_channels[i]
            
            layers += [TemporalBlock(
                in_channels, out_channels, kernel_size, stride=1, 
                dilation=dilation_size,
                padding=(kernel_size-1) * dilation_size, 
                dropout=dropout
            )]

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


class TCNNet(nn.Module):
    """TCN-based neural network for time series forecasting."""
    
    def __init__(
        self,
        input_size: int,
        output_size: int,
        num_channels: List[int],
        kernel_size: int = 2,
        dropout: float = 0.2
    ):
        super(TCNNet, self).__init__()
        
        self.tcn = TemporalConvNet(
            input_size, num_channels, kernel_size, dropout
        )
        
        self.fc = nn.Linear(num_channels[-1], output_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x shape: (batch_size, sequence_length, input_size)
        # TCN expects: (batch_size, input_size, sequence_length)
        x = x.transpose(1, 2)
        
        # TCN forward pass
        tcn_out = self.tcn(x)  # (batch_size, num_channels[-1], sequence_length)
        
        # Use the last time step
        last_output = tcn_out[:, :, -1]  # (batch_size, num_channels[-1])
        
        # Final prediction
        out = self.dropout(last_output)
        out = self.fc(out)
        
        return out


class TCNDataset(Dataset):
    """Dataset for TCN model."""
    
    def __init__(self, sequences: np.ndarray, targets: np.ndarray):
        self.sequences = sequences
        self.targets = targets
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        return {
            'sequence': torch.FloatTensor(self.sequences[idx]),
            'target': torch.FloatTensor(self.targets[idx])
        }


class TCNModel(BaseModel):
    """Temporal Convolutional Networks (TCN) model for time series forecasting.
    
    TCN learns faster than LSTM and can provide better results in some cases.
    It uses dilated convolutions to capture long-range dependencies efficiently.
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
        sequence_length = model_params.get("sequence_length", 30)
        num_channels = model_params.get("num_channels", [64, 64, 64, 64])
        kernel_size = model_params.get("kernel_size", 3)
        dropout = model_params.get("dropout", 0.2)
        epochs = model_params.get("epochs", 100)
        batch_size = model_params.get("batch_size", 32)
        learning_rate = model_params.get("learning_rate", 0.001)
        scaler_type = model_params.get("scaler_type", "standard")  # "standard", "minmax"
        
        # Check if this is multi-product data
        is_multi_product = product_column in df.columns and df[product_column].nunique() > 1
        
        try:
            if is_multi_product:
                return self._predict_multi_product(
                    df, horizon, freq, product_column, feature_columns,
                    sequence_length, num_channels, kernel_size, dropout,
                    epochs, batch_size, learning_rate, scaler_type, confidence_interval
                )
            else:
                return self._predict_single_product(
                    df, horizon, freq, feature_columns, sequence_length,
                    num_channels, kernel_size, dropout, epochs, batch_size,
                    learning_rate, scaler_type, confidence_interval
                )
        except Exception as e:
            raise RuntimeError(f"TCN model failed: {str(e)}")
    
    def _predict_multi_product(
        self,
        df: pd.DataFrame,
        horizon: int,
        freq: str,
        product_column: str,
        feature_columns: List[str],
        sequence_length: int,
        num_channels: List[int],
        kernel_size: int,
        dropout: float,
        epochs: int,
        batch_size: int,
        learning_rate: float,
        scaler_type: str,
        confidence_interval: bool,
    ) -> Dict[str, Any]:
        """Multi-product TCN forecasting."""
        
        products = df[product_column].unique()
        all_sequences = []
        all_targets = []
        product_scalers = {}
        product_info = {}
        
        # Prepare scaler
        scaler_class = StandardScaler if scaler_type == "standard" else MinMaxScaler
        
        # Process each product's time series
        for product in products:
            product_df = df[df[product_column] == product].sort_values('ds')
            
            if len(product_df) < sequence_length + horizon:
                continue  # Skip products with insufficient data
            
            # Prepare features
            feature_data = []
            if feature_columns:
                for col in feature_columns:
                    if col in product_df.columns:
                        feature_data.append(product_df[col].values)
            
            # Combine target and features
            if feature_data:
                all_features = np.column_stack([product_df['y'].values] + feature_data)
                input_size = len(feature_data) + 1
            else:
                all_features = product_df['y'].values.reshape(-1, 1)
                input_size = 1
            
            # Scale the data
            scaler = scaler_class()
            scaled_features = scaler.fit_transform(all_features)
            product_scalers[product] = (scaler, input_size)
            
            # Create sequences
            sequences, targets = self._create_sequences(
                scaled_features, sequence_length, horizon, input_size
            )
            
            all_sequences.extend(sequences)
            all_targets.extend(targets)
            
            product_info[product] = {
                'data_points': len(product_df),
                'sequences_created': len(sequences),
                'input_features': input_size
            }
        
        if len(all_sequences) == 0:
            raise ValueError("No products have sufficient data for training")
        
        # Convert to numpy arrays
        X = np.array(all_sequences)
        y = np.array(all_targets)
        
        # Determine input size from data
        input_size = X.shape[2]
        
        # Create dataset and dataloader
        dataset = TCNDataset(X, y)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        # Initialize model
        model = TCNNet(
            input_size=input_size,
            output_size=horizon,
            num_channels=num_channels,
            kernel_size=kernel_size,
            dropout=dropout
        )
        
        # Train the model
        model = self._train_model(model, dataloader, epochs, learning_rate)
        
        # Generate forecasts for each product
        all_forecasts = []
        
        for product in products:
            if product not in product_scalers:
                continue
            
            product_df = df[df[product_column] == product].sort_values('ds')
            scaler, prod_input_size = product_scalers[product]
            
            # Prepare input features for this product
            feature_data = []
            if feature_columns:
                for col in feature_columns:
                    if col in product_df.columns:
                        feature_data.append(product_df[col].values)
            
            if feature_data:
                all_features = np.column_stack([product_df['y'].values] + feature_data)
            else:
                all_features = product_df['y'].values.reshape(-1, 1)
            
            # Get the last sequence_length points
            last_sequence = scaler.transform(all_features)[-sequence_length:]
            
            # Generate forecast
            forecast, forecast_lower, forecast_upper = self._generate_forecast(
                model, last_sequence, scaler, confidence_interval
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
                "name": "tcn_multi_product",
                "products_forecasted": len(all_forecasts),
                "total_sequences_trained": len(all_sequences),
                "sequence_length": sequence_length,
                "num_channels": num_channels,
                "kernel_size": kernel_size,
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
        sequence_length: int,
        num_channels: List[int],
        kernel_size: int,
        dropout: float,
        epochs: int,
        batch_size: int,
        learning_rate: float,
        scaler_type: str,
        confidence_interval: bool,
    ) -> Dict[str, Any]:
        """Single product TCN forecasting."""
        
        df_sorted = df.sort_values('ds')
        
        if len(df_sorted) < sequence_length + horizon:
            raise ValueError(f"Insufficient data. Need at least {sequence_length + horizon} points")
        
        # Prepare features
        feature_data = []
        if feature_columns:
            for col in feature_columns:
                if col in df_sorted.columns:
                    feature_data.append(df_sorted[col].values)
        
        # Combine target and features
        if feature_data:
            all_features = np.column_stack([df_sorted['y'].values] + feature_data)
            input_size = len(feature_data) + 1
        else:
            all_features = df_sorted['y'].values.reshape(-1, 1)
            input_size = 1
        
        # Scale the data
        scaler_class = StandardScaler if scaler_type == "standard" else MinMaxScaler
        scaler = scaler_class()
        scaled_features = scaler.fit_transform(all_features)
        
        # Create sequences
        sequences, targets = self._create_sequences(
            scaled_features, sequence_length, horizon, input_size
        )
        
        if len(sequences) == 0:
            raise ValueError("No sequences could be created from the data")
        
        # Convert to numpy arrays
        X = np.array(sequences)
        y = np.array(targets)
        
        # Create dataset and dataloader
        dataset = TCNDataset(X, y)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        # Initialize and train model
        model = TCNNet(
            input_size=input_size,
            output_size=horizon,
            num_channels=num_channels,
            kernel_size=kernel_size,
            dropout=dropout
        )
        
        model = self._train_model(model, dataloader, epochs, learning_rate)
        
        # Generate forecast
        last_sequence = scaled_features[-sequence_length:]
        forecast, forecast_lower, forecast_upper = self._generate_forecast(
            model, last_sequence, scaler, confidence_interval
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
                "name": "tcn_single_product",
                "sequence_length": sequence_length,
                "num_channels": num_channels,
                "kernel_size": kernel_size,
                "input_features": input_size,
                "epochs_trained": epochs,
                "sequences_trained": len(sequences),
            },
        }
        
        if confidence_interval:
            result["yhat_lower"] = forecast_lower.tolist()
            result["yhat_upper"] = forecast_upper.tolist()
        
        return result
    
    def _create_sequences(
        self, data: np.ndarray, sequence_length: int, horizon: int, input_size: int
    ) -> Tuple[List, List]:
        """Create sequences for training."""
        sequences = []
        targets = []
        
        for i in range(len(data) - sequence_length - horizon + 1):
            # Input sequence (all features)
            seq = data[i:i + sequence_length]
            # Target (only the first column, which is 'y')
            target = data[i + sequence_length:i + sequence_length + horizon, 0]
            
            sequences.append(seq)
            targets.append(target)
        
        return sequences, targets
    
    def _train_model(
        self, model: TCNNet, dataloader: DataLoader, epochs: int, learning_rate: float
    ) -> TCNNet:
        """Train the TCN model."""
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        criterion = nn.MSELoss()
        model.train()
        
        for epoch in range(epochs):
            epoch_loss = 0
            for batch in dataloader:
                optimizer.zero_grad()
                
                sequence = batch['sequence']
                target = batch['target']
                
                output = model(sequence)
                loss = criterion(output, target)
                
                loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                
                optimizer.step()
                epoch_loss += loss.item()
            
            if epoch % 20 == 0:
                avg_loss = epoch_loss / len(dataloader)
                # print(f"Epoch {epoch}, Average Loss: {avg_loss:.4f}")
        
        return model
    
    def _generate_forecast(
        self,
        model: TCNNet,
        last_sequence: np.ndarray,
        scaler: StandardScaler,
        confidence_interval: bool,
        num_samples: int = 50,
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        """Generate forecasts with optional confidence intervals."""
        model.eval()
        
        with torch.no_grad():
            sequence_tensor = torch.FloatTensor(last_sequence).unsqueeze(0)
            
            if confidence_interval:
                # Generate multiple forecasts with dropout for uncertainty estimation
                model.train()  # Enable dropout
                forecasts = []
                
                for _ in range(num_samples):
                    forecast = model(sequence_tensor)
                    forecasts.append(forecast.squeeze().numpy())
                
                forecasts = np.array(forecasts)
                
                # Calculate statistics
                forecast_mean = np.mean(forecasts, axis=0)
                forecast_lower = np.percentile(forecasts, 5, axis=0)
                forecast_upper = np.percentile(forecasts, 95, axis=0)
                
                # Scale back to original range (only the target variable)
                if scaler.n_features_in_ > 1:
                    # Multi-variate case
                    dummy_array = np.zeros((len(forecast_mean), scaler.n_features_in_))
                    dummy_array[:, 0] = forecast_mean
                    forecast_scaled = scaler.inverse_transform(dummy_array)[:, 0]
                    
                    dummy_array[:, 0] = forecast_lower
                    forecast_lower_scaled = scaler.inverse_transform(dummy_array)[:, 0]
                    
                    dummy_array[:, 0] = forecast_upper
                    forecast_upper_scaled = scaler.inverse_transform(dummy_array)[:, 0]
                else:
                    # Uni-variate case
                    forecast_scaled = scaler.inverse_transform(forecast_mean.reshape(-1, 1)).flatten()
                    forecast_lower_scaled = scaler.inverse_transform(forecast_lower.reshape(-1, 1)).flatten()
                    forecast_upper_scaled = scaler.inverse_transform(forecast_upper.reshape(-1, 1)).flatten()
                
                return forecast_scaled, forecast_lower_scaled, forecast_upper_scaled
            else:
                forecast = model(sequence_tensor)
                forecast_np = forecast.squeeze().numpy()
                
                # Scale back to original range
                if scaler.n_features_in_ > 1:
                    dummy_array = np.zeros((len(forecast_np), scaler.n_features_in_))
                    dummy_array[:, 0] = forecast_np
                    forecast_scaled = scaler.inverse_transform(dummy_array)[:, 0]
                else:
                    forecast_scaled = scaler.inverse_transform(forecast_np.reshape(-1, 1)).flatten()
                
                return forecast_scaled, None, None
    
    def _infer_freq(self, dates: pd.Series) -> str:
        """Infer frequency from date series."""
        try:
            freq = pd.infer_freq(dates)
            return freq if freq else "D"
        except Exception:
            return "D"
