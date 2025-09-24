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


class NBeatsBlock(nn.Module):
    """N-BEATS block implementation."""
    
    def __init__(
        self,
        input_size: int,
        theta_size: int,
        basis_function: nn.Module,
        layers: int = 4,
        layer_size: int = 256,
    ):
        super().__init__()
        
        self.input_size = input_size
        self.theta_size = theta_size
        self.basis_function = basis_function
        
        # Fully connected layers
        layers_list = [nn.Linear(input_size, layer_size), nn.ReLU()]
        for _ in range(layers - 1):
            layers_list.extend([nn.Linear(layer_size, layer_size), nn.ReLU()])
        
        self.fc_layers = nn.Sequential(*layers_list)
        self.theta_layer = nn.Linear(layer_size, theta_size)
    
    def forward(self, x):
        # x shape: (batch_size, input_size)
        h = self.fc_layers(x)
        theta = self.theta_layer(h)
        
        backcast, forecast = self.basis_function(theta)
        return backcast, forecast


class GenericBasisFunction(nn.Module):
    """Generic basis function for N-BEATS."""
    
    def __init__(self, backcast_size: int, forecast_size: int, theta_size: int):
        super().__init__()
        self.backcast_size = backcast_size
        self.forecast_size = forecast_size
        self.theta_size = theta_size
        
    def forward(self, theta):
        # theta shape: (batch_size, theta_size)
        batch_size = theta.shape[0]
        
        # Split theta for backcast and forecast
        backcast_theta = theta[:, :self.backcast_size]
        forecast_theta = theta[:, -self.forecast_size:]
        
        return backcast_theta, forecast_theta


class TrendBasisFunction(nn.Module):
    """Trend basis function for N-BEATS."""
    
    def __init__(self, backcast_size: int, forecast_size: int, degree: int = 3):
        super().__init__()
        self.backcast_size = backcast_size
        self.forecast_size = forecast_size
        self.degree = degree
        
        # Create polynomial basis
        backcast_time = torch.arange(backcast_size, dtype=torch.float32) / backcast_size
        forecast_time = torch.arange(forecast_size, dtype=torch.float32) / forecast_size
        
        self.register_buffer('backcast_basis', self._create_basis(backcast_time, degree))
        self.register_buffer('forecast_basis', self._create_basis(forecast_time, degree))
    
    def _create_basis(self, time, degree):
        basis = torch.stack([time**i for i in range(degree + 1)], dim=1)
        return basis
    
    def forward(self, theta):
        # theta shape: (batch_size, degree + 1)
        batch_size = theta.shape[0]
        
        backcast = torch.matmul(self.backcast_basis, theta.T).T
        forecast = torch.matmul(self.forecast_basis, theta.T).T
        
        return backcast, forecast


class SeasonalityBasisFunction(nn.Module):
    """Seasonality basis function for N-BEATS."""
    
    def __init__(self, backcast_size: int, forecast_size: int, harmonics: int = 5):
        super().__init__()
        self.backcast_size = backcast_size
        self.forecast_size = forecast_size
        self.harmonics = harmonics
        
        # Create fourier basis
        backcast_time = 2 * np.pi * torch.arange(backcast_size, dtype=torch.float32) / backcast_size
        forecast_time = 2 * np.pi * torch.arange(forecast_size, dtype=torch.float32) / forecast_size
        
        self.register_buffer('backcast_basis', self._create_fourier_basis(backcast_time, harmonics))
        self.register_buffer('forecast_basis', self._create_fourier_basis(forecast_time, harmonics))
    
    def _create_fourier_basis(self, time, harmonics):
        basis_functions = []
        for i in range(1, harmonics + 1):
            basis_functions.extend([torch.cos(i * time), torch.sin(i * time)])
        return torch.stack(basis_functions, dim=1)
    
    def forward(self, theta):
        # theta shape: (batch_size, 2 * harmonics)
        backcast = torch.matmul(self.backcast_basis, theta.T).T
        forecast = torch.matmul(self.forecast_basis, theta.T).T
        
        return backcast, forecast


class NBeatsNet(nn.Module):
    """N-BEATS neural network implementation."""
    
    def __init__(
        self,
        backcast_size: int,
        forecast_size: int,
        stack_types: List[str] = ["generic", "trend", "seasonality"],
        nb_blocks_per_stack: int = 3,
        hidden_layer_units: int = 256,
        nb_harmonics: int = 5,
        nb_polynomials: int = 3,
    ):
        super().__init__()
        
        self.backcast_size = backcast_size
        self.forecast_size = forecast_size
        self.stack_types = stack_types
        self.nb_blocks_per_stack = nb_blocks_per_stack
        
        # Create stacks
        self.stacks = nn.ModuleList()
        
        for stack_type in stack_types:
            stack_blocks = nn.ModuleList()
            
            for _ in range(nb_blocks_per_stack):
                if stack_type == "generic":
                    theta_size = backcast_size + forecast_size
                    basis_function = GenericBasisFunction(
                        backcast_size, forecast_size, theta_size
                    )
                elif stack_type == "trend":
                    theta_size = nb_polynomials + 1
                    basis_function = TrendBasisFunction(
                        backcast_size, forecast_size, nb_polynomials
                    )
                elif stack_type == "seasonality":
                    theta_size = 2 * nb_harmonics
                    basis_function = SeasonalityBasisFunction(
                        backcast_size, forecast_size, nb_harmonics
                    )
                else:
                    raise ValueError(f"Unknown stack type: {stack_type}")
                
                block = NBeatsBlock(
                    input_size=backcast_size,
                    theta_size=theta_size,
                    basis_function=basis_function,
                    layers=4,
                    layer_size=hidden_layer_units,
                )
                stack_blocks.append(block)
            
            self.stacks.append(stack_blocks)
    
    def forward(self, x):
        # x shape: (batch_size, backcast_size)
        residual = x
        forecast = torch.zeros(x.shape[0], self.forecast_size, device=x.device)
        
        for stack in self.stacks:
            for block in stack:
                backcast, block_forecast = block(residual)
                residual = residual - backcast
                forecast = forecast + block_forecast
        
        return forecast


class NBeatsDataset(Dataset):
    """Dataset for N-BEATS model."""
    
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


class NBeatsModel(BaseModel):
    """N-BEATS model for time series forecasting.
    
    N-BEATS is a deep learning model that's particularly strong for both
    single and multi-product forecasting. It uses interpretable basis
    functions and can capture complex patterns in time series data.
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
        
        # Model hyperparameters
        backcast_size = model_params.get("backcast_size", min(50, len(df) // 2))
        stack_types = model_params.get("stack_types", ["generic", "trend", "seasonality"])
        nb_blocks_per_stack = model_params.get("nb_blocks_per_stack", 3)
        hidden_layer_units = model_params.get("hidden_layer_units", 256)
        epochs = model_params.get("epochs", 100)
        batch_size = model_params.get("batch_size", 32)
        learning_rate = model_params.get("learning_rate", 0.001)
        
        # Check if this is multi-product data
        is_multi_product = product_column in df.columns and df[product_column].nunique() > 1
        
        try:
            if is_multi_product:
                return self._predict_multi_product(
                    df, horizon, freq, product_column, backcast_size,
                    stack_types, nb_blocks_per_stack, hidden_layer_units,
                    epochs, batch_size, learning_rate, confidence_interval
                )
            else:
                return self._predict_single_product(
                    df, horizon, freq, backcast_size, stack_types,
                    nb_blocks_per_stack, hidden_layer_units, epochs,
                    batch_size, learning_rate, confidence_interval
                )
        except Exception as e:
            raise RuntimeError(f"N-BEATS model failed: {str(e)}")
    
    def _predict_multi_product(
        self,
        df: pd.DataFrame,
        horizon: int,
        freq: str,
        product_column: str,
        backcast_size: int,
        stack_types: List[str],
        nb_blocks_per_stack: int,
        hidden_layer_units: int,
        epochs: int,
        batch_size: int,
        learning_rate: float,
        confidence_interval: bool,
    ) -> Dict[str, Any]:
        """Multi-product N-BEATS forecasting."""
        
        products = df[product_column].unique()
        all_sequences = []
        all_targets = []
        product_scalers = {}
        product_info = {}
        
        # Process each product's time series
        for product in products:
            product_df = df[df[product_column] == product].sort_values('ds')
            
            if len(product_df) < backcast_size + horizon:
                continue  # Skip products with insufficient data
            
            # Scale the target variable
            scaler = StandardScaler()
            y_scaled = scaler.fit_transform(product_df[['y']]).flatten()
            product_scalers[product] = scaler
            
            # Create sequences
            sequences, targets = self._create_sequences(y_scaled, backcast_size, horizon)
            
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
        
        # Create dataset and dataloader
        dataset = NBeatsDataset(X, y)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        # Initialize model
        model = NBeatsNet(
            backcast_size=backcast_size,
            forecast_size=horizon,
            stack_types=stack_types,
            nb_blocks_per_stack=nb_blocks_per_stack,
            hidden_layer_units=hidden_layer_units,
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
            
            # Get the last backcast_size points
            last_sequence = scaler.transform(
                product_df[['y']].tail(backcast_size)
            ).flatten()
            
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
                "name": "nbeats_multi_product",
                "products_forecasted": len(all_forecasts),
                "total_sequences_trained": len(all_sequences),
                "backcast_size": backcast_size,
                "stack_types": stack_types,
                "epochs_trained": epochs,
                "product_details": product_info,
            },
        }
    
    def _predict_single_product(
        self,
        df: pd.DataFrame,
        horizon: int,
        freq: str,
        backcast_size: int,
        stack_types: List[str],
        nb_blocks_per_stack: int,
        hidden_layer_units: int,
        epochs: int,
        batch_size: int,
        learning_rate: float,
        confidence_interval: bool,
    ) -> Dict[str, Any]:
        """Single product N-BEATS forecasting."""
        
        df_sorted = df.sort_values('ds')
        
        if len(df_sorted) < backcast_size + horizon:
            raise ValueError(f"Insufficient data. Need at least {backcast_size + horizon} points")
        
        # Scale the target variable
        scaler = StandardScaler()
        y_scaled = scaler.fit_transform(df_sorted[['y']]).flatten()
        
        # Create sequences
        sequences, targets = self._create_sequences(y_scaled, backcast_size, horizon)
        
        if len(sequences) == 0:
            raise ValueError("No sequences could be created from the data")
        
        # Convert to numpy arrays
        X = np.array(sequences)
        y = np.array(targets)
        
        # Create dataset and dataloader
        dataset = NBeatsDataset(X, y)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        # Initialize and train model
        model = NBeatsNet(
            backcast_size=backcast_size,
            forecast_size=horizon,
            stack_types=stack_types,
            nb_blocks_per_stack=nb_blocks_per_stack,
            hidden_layer_units=hidden_layer_units,
        )
        
        model = self._train_model(model, dataloader, epochs, learning_rate)
        
        # Generate forecast
        last_sequence = y_scaled[-backcast_size:]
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
                "name": "nbeats_single_product",
                "backcast_size": backcast_size,
                "stack_types": stack_types,
                "epochs_trained": epochs,
                "sequences_trained": len(sequences),
            },
        }
        
        if confidence_interval:
            result["yhat_lower"] = forecast_lower.tolist()
            result["yhat_upper"] = forecast_upper.tolist()
        
        return result
    
    def _create_sequences(
        self, data: np.ndarray, backcast_size: int, forecast_size: int
    ) -> Tuple[List, List]:
        """Create sequences for training."""
        sequences = []
        targets = []
        
        for i in range(len(data) - backcast_size - forecast_size + 1):
            seq = data[i:i + backcast_size]
            target = data[i + backcast_size:i + backcast_size + forecast_size]
            sequences.append(seq)
            targets.append(target)
        
        return sequences, targets
    
    def _train_model(
        self, model: NBeatsNet, dataloader: DataLoader, epochs: int, learning_rate: float
    ) -> NBeatsNet:
        """Train the N-BEATS model."""
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        criterion = nn.MSELoss()
        model.train()
        
        for epoch in range(epochs):
            epoch_loss = 0
            for batch in dataloader:
                optimizer.zero_grad()
                
                sequence = batch['sequence']
                target = batch['target']
                
                forecast = model(sequence)
                loss = criterion(forecast, target)
                
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            
            if epoch % 20 == 0:
                avg_loss = epoch_loss / len(dataloader)
                # print(f"Epoch {epoch}, Average Loss: {avg_loss:.4f}")
        
        return model
    
    def _generate_forecast(
        self,
        model: NBeatsNet,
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
                
                # Scale back to original range
                forecast_scaled = scaler.inverse_transform(forecast_mean.reshape(-1, 1)).flatten()
                forecast_lower_scaled = scaler.inverse_transform(forecast_lower.reshape(-1, 1)).flatten()
                forecast_upper_scaled = scaler.inverse_transform(forecast_upper.reshape(-1, 1)).flatten()
                
                return forecast_scaled, forecast_lower_scaled, forecast_upper_scaled
            else:
                forecast = model(sequence_tensor)
                forecast_scaled = scaler.inverse_transform(
                    forecast.squeeze().numpy().reshape(-1, 1)
                ).flatten()
                
                return forecast_scaled, None, None
    
    def _infer_freq(self, dates: pd.Series) -> str:
        """Infer frequency from date series."""
        try:
            freq = pd.infer_freq(dates)
            return freq if freq else "D"
        except Exception:
            return "D"
