from typing import Any, Dict, List, Optional, Tuple
import warnings
import math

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


class PositionalEncoding(nn.Module):
    """Positional encoding for transformer models."""
    
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x shape: (seq_len, batch_size, d_model)
        x = x + self.pe[:x.size(0)]
        return self.dropout(x)


class TimeSeriesTransformer(nn.Module):
    """Transformer model for time series forecasting."""
    
    def __init__(
        self,
        input_size: int,
        d_model: int = 64,
        nhead: int = 8,
        num_encoder_layers: int = 6,
        num_decoder_layers: int = 6,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        output_size: int = 1,
        max_len: int = 5000,
    ):
        super().__init__()
        
        self.d_model = d_model
        self.input_size = input_size
        self.output_size = output_size
        
        # Input projection
        self.input_projection = nn.Linear(input_size, d_model)
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model, dropout, max_len)
        
        # Transformer
        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=False  # (seq_len, batch_size, d_model)
        )
        
        # Output projection
        self.output_projection = nn.Linear(d_model, output_size)
        
        self.init_weights()
    
    def init_weights(self):
        """Initialize weights."""
        initrange = 0.1
        self.input_projection.weight.data.uniform_(-initrange, initrange)
        self.output_projection.bias.data.zero_()
        self.output_projection.weight.data.uniform_(-initrange, initrange)
    
    def forward(self, src, tgt):
        # src shape: (batch_size, src_seq_len, input_size)
        # tgt shape: (batch_size, tgt_seq_len, input_size)
        
        # Transpose to (seq_len, batch_size, input_size)
        src = src.transpose(0, 1)
        tgt = tgt.transpose(0, 1)
        
        # Project to d_model
        src = self.input_projection(src) * math.sqrt(self.d_model)
        tgt = self.input_projection(tgt) * math.sqrt(self.d_model)
        
        # Add positional encoding
        src = self.pos_encoder(src)
        tgt = self.pos_encoder(tgt)
        
        # Create masks
        tgt_mask = self._generate_square_subsequent_mask(tgt.size(0)).to(tgt.device)
        
        # Transformer forward pass
        output = self.transformer(src, tgt, tgt_mask=tgt_mask)
        
        # Project to output size
        output = self.output_projection(output)
        
        # Transpose back to (batch_size, seq_len, output_size)
        output = output.transpose(0, 1)
        
        return output
    
    def _generate_square_subsequent_mask(self, sz):
        """Generate mask for decoder."""
        mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask


class InformerModel(nn.Module):
    """Simplified Informer model for long sequence time-series forecasting."""
    
    def __init__(
        self,
        input_size: int,
        d_model: int = 64,
        n_heads: int = 8,
        e_layers: int = 3,
        d_layers: int = 2,
        d_ff: int = 256,
        dropout: float = 0.1,
        output_size: int = 1,
        factor: int = 5,
    ):
        super().__init__()
        
        self.d_model = d_model
        self.input_size = input_size
        self.output_size = output_size
        
        # Input embedding
        self.enc_embedding = nn.Linear(input_size, d_model)
        self.dec_embedding = nn.Linear(input_size, d_model)
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model, dropout)
        
        # Encoder layers (simplified - using standard transformer encoder)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=False
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=e_layers)
        
        # Decoder layers
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=False
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=d_layers)
        
        # Output projection
        self.projection = nn.Linear(d_model, output_size)
        
    def forward(self, enc_input, dec_input):
        # enc_input: (batch_size, enc_seq_len, input_size)
        # dec_input: (batch_size, dec_seq_len, input_size)
        
        # Transpose for transformer
        enc_input = enc_input.transpose(0, 1)  # (enc_seq_len, batch_size, input_size)
        dec_input = dec_input.transpose(0, 1)  # (dec_seq_len, batch_size, input_size)
        
        # Embedding
        enc_out = self.enc_embedding(enc_input) * math.sqrt(self.d_model)
        dec_out = self.dec_embedding(dec_input) * math.sqrt(self.d_model)
        
        # Positional encoding
        enc_out = self.pos_encoder(enc_out)
        dec_out = self.pos_encoder(dec_out)
        
        # Encoder
        memory = self.encoder(enc_out)
        
        # Decoder with causal mask
        tgt_mask = self._generate_square_subsequent_mask(dec_out.size(0)).to(dec_out.device)
        dec_out = self.decoder(dec_out, memory, tgt_mask=tgt_mask)
        
        # Output projection
        output = self.projection(dec_out)
        
        # Transpose back
        output = output.transpose(0, 1)  # (batch_size, dec_seq_len, output_size)
        
        return output
    
    def _generate_square_subsequent_mask(self, sz):
        """Generate mask for decoder."""
        mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask


class TransformerDataset(Dataset):
    """Dataset for Transformer models."""
    
    def __init__(self, encoder_sequences: np.ndarray, decoder_inputs: np.ndarray, targets: np.ndarray):
        self.encoder_sequences = encoder_sequences
        self.decoder_inputs = decoder_inputs
        self.targets = targets
    
    def __len__(self):
        return len(self.encoder_sequences)
    
    def __getitem__(self, idx):
        return {
            'encoder_input': torch.FloatTensor(self.encoder_sequences[idx]),
            'decoder_input': torch.FloatTensor(self.decoder_inputs[idx]),
            'target': torch.FloatTensor(self.targets[idx])
        }


class TransformerModel(BaseModel):
    """Transformer models (Informer, TFT-style) for time series forecasting.
    
    These models provide state-of-the-art performance especially for multi-product,
    long-term and complex time series forecasting scenarios.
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
        encoder_length = model_params.get("encoder_length", 60)
        decoder_length = horizon  # Decoder length equals forecast horizon
        d_model = model_params.get("d_model", 64)
        n_heads = model_params.get("n_heads", 8)
        e_layers = model_params.get("e_layers", 3)
        d_layers = model_params.get("d_layers", 2)
        d_ff = model_params.get("d_ff", 256)
        dropout = model_params.get("dropout", 0.1)
        model_type = model_params.get("model_type", "informer")  # "transformer", "informer"
        epochs = model_params.get("epochs", 50)
        batch_size = model_params.get("batch_size", 16)
        learning_rate = model_params.get("learning_rate", 0.0001)
        scaler_type = model_params.get("scaler_type", "standard")
        
        # Check if this is multi-product data
        is_multi_product = product_column in df.columns and df[product_column].nunique() > 1
        
        try:
            if is_multi_product:
                return self._predict_multi_product(
                    df, horizon, freq, product_column, feature_columns,
                    encoder_length, decoder_length, d_model, n_heads,
                    e_layers, d_layers, d_ff, dropout, model_type,
                    epochs, batch_size, learning_rate, scaler_type, confidence_interval
                )
            else:
                return self._predict_single_product(
                    df, horizon, freq, feature_columns, encoder_length,
                    decoder_length, d_model, n_heads, e_layers, d_layers,
                    d_ff, dropout, model_type, epochs, batch_size,
                    learning_rate, scaler_type, confidence_interval
                )
        except Exception as e:
            raise RuntimeError(f"Transformer model failed: {str(e)}")
    
    def _predict_multi_product(
        self,
        df: pd.DataFrame,
        horizon: int,
        freq: str,
        product_column: str,
        feature_columns: List[str],
        encoder_length: int,
        decoder_length: int,
        d_model: int,
        n_heads: int,
        e_layers: int,
        d_layers: int,
        d_ff: int,
        dropout: float,
        model_type: str,
        epochs: int,
        batch_size: int,
        learning_rate: float,
        scaler_type: str,
        confidence_interval: bool,
    ) -> Dict[str, Any]:
        """Multi-product Transformer forecasting."""
        
        products = df[product_column].unique()
        all_encoder_seqs = []
        all_decoder_inputs = []
        all_targets = []
        product_scalers = {}
        product_info = {}
        
        # Prepare scaler
        scaler_class = StandardScaler if scaler_type == "standard" else MinMaxScaler
        
        # Process each product's time series
        for product in products:
            product_df = df[df[product_column] == product].sort_values('ds')
            
            if len(product_df) < encoder_length + decoder_length:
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
            enc_seqs, dec_inputs, targets = self._create_transformer_sequences(
                scaled_features, encoder_length, decoder_length, input_size
            )
            
            all_encoder_seqs.extend(enc_seqs)
            all_decoder_inputs.extend(dec_inputs)
            all_targets.extend(targets)
            
            product_info[product] = {
                'data_points': len(product_df),
                'sequences_created': len(enc_seqs),
                'input_features': input_size
            }
        
        if len(all_encoder_seqs) == 0:
            raise ValueError("No products have sufficient data for training")
        
        # Convert to numpy arrays
        X_enc = np.array(all_encoder_seqs)
        X_dec = np.array(all_decoder_inputs)
        y = np.array(all_targets)
        
        # Determine input size from data
        input_size = X_enc.shape[2]
        
        # Create dataset and dataloader
        dataset = TransformerDataset(X_enc, X_dec, y)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        # Initialize model
        if model_type.lower() == "informer":
            model = InformerModel(
                input_size=input_size,
                d_model=d_model,
                n_heads=n_heads,
                e_layers=e_layers,
                d_layers=d_layers,
                d_ff=d_ff,
                dropout=dropout,
                output_size=1,
            )
        else:  # Default transformer
            model = TimeSeriesTransformer(
                input_size=input_size,
                d_model=d_model,
                nhead=n_heads,
                num_encoder_layers=e_layers,
                num_decoder_layers=d_layers,
                dim_feedforward=d_ff,
                dropout=dropout,
                output_size=1,
            )
        
        # Train the model
        model = self._train_transformer_model(model, dataloader, epochs, learning_rate)
        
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
            
            # Get the last encoder_length points for encoder input
            encoder_input = scaler.transform(all_features)[-encoder_length:]
            
            # Generate forecast
            forecast, forecast_lower, forecast_upper = self._generate_transformer_forecast(
                model, encoder_input, decoder_length, scaler, confidence_interval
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
                "name": f"{model_type}_multi_product",
                "model_type": model_type,
                "products_forecasted": len(all_forecasts),
                "total_sequences_trained": len(all_encoder_seqs),
                "encoder_length": encoder_length,
                "decoder_length": decoder_length,
                "d_model": d_model,
                "n_heads": n_heads,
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
        encoder_length: int,
        decoder_length: int,
        d_model: int,
        n_heads: int,
        e_layers: int,
        d_layers: int,
        d_ff: int,
        dropout: float,
        model_type: str,
        epochs: int,
        batch_size: int,
        learning_rate: float,
        scaler_type: str,
        confidence_interval: bool,
    ) -> Dict[str, Any]:
        """Single product Transformer forecasting."""
        
        df_sorted = df.sort_values('ds')
        
        if len(df_sorted) < encoder_length + decoder_length:
            raise ValueError(f"Insufficient data. Need at least {encoder_length + decoder_length} points")
        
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
        enc_seqs, dec_inputs, targets = self._create_transformer_sequences(
            scaled_features, encoder_length, decoder_length, input_size
        )
        
        if len(enc_seqs) == 0:
            raise ValueError("No sequences could be created from the data")
        
        # Convert to numpy arrays
        X_enc = np.array(enc_seqs)
        X_dec = np.array(dec_inputs)
        y = np.array(targets)
        
        # Create dataset and dataloader
        dataset = TransformerDataset(X_enc, X_dec, y)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        # Initialize model
        if model_type.lower() == "informer":
            model = InformerModel(
                input_size=input_size,
                d_model=d_model,
                n_heads=n_heads,
                e_layers=e_layers,
                d_layers=d_layers,
                d_ff=d_ff,
                dropout=dropout,
                output_size=1,
            )
        else:  # Default transformer
            model = TimeSeriesTransformer(
                input_size=input_size,
                d_model=d_model,
                nhead=n_heads,
                num_encoder_layers=e_layers,
                num_decoder_layers=d_layers,
                dim_feedforward=d_ff,
                dropout=dropout,
                output_size=1,
            )
        
        model = self._train_transformer_model(model, dataloader, epochs, learning_rate)
        
        # Generate forecast
        encoder_input = scaled_features[-encoder_length:]
        forecast, forecast_lower, forecast_upper = self._generate_transformer_forecast(
            model, encoder_input, decoder_length, scaler, confidence_interval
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
                "name": f"{model_type}_single_product",
                "model_type": model_type,
                "encoder_length": encoder_length,
                "decoder_length": decoder_length,
                "d_model": d_model,
                "n_heads": n_heads,
                "input_features": input_size,
                "epochs_trained": epochs,
                "sequences_trained": len(enc_seqs),
            },
        }
        
        if confidence_interval:
            result["yhat_lower"] = forecast_lower.tolist()
            result["yhat_upper"] = forecast_upper.tolist()
        
        return result
    
    def _create_transformer_sequences(
        self, data: np.ndarray, encoder_length: int, decoder_length: int, input_size: int
    ) -> Tuple[List, List, List]:
        """Create sequences for transformer training."""
        encoder_seqs = []
        decoder_inputs = []
        targets = []
        
        for i in range(len(data) - encoder_length - decoder_length + 1):
            # Encoder input: historical data
            enc_seq = data[i:i + encoder_length]
            
            # Decoder input: last point of encoder + zeros for future
            dec_input = np.zeros((decoder_length, input_size))
            dec_input[0] = data[i + encoder_length - 1]  # Start with last known point
            
            # Target: actual future values (only the target variable)
            target = data[i + encoder_length:i + encoder_length + decoder_length, 0]
            
            encoder_seqs.append(enc_seq)
            decoder_inputs.append(dec_input)
            targets.append(target)
        
        return encoder_seqs, decoder_inputs, targets
    
    def _train_transformer_model(
        self, model, dataloader: DataLoader, epochs: int, learning_rate: float
    ):
        """Train the Transformer model."""
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        criterion = nn.MSELoss()
        model.train()
        
        for epoch in range(epochs):
            epoch_loss = 0
            for batch in dataloader:
                optimizer.zero_grad()
                
                encoder_input = batch['encoder_input']
                decoder_input = batch['decoder_input']
                target = batch['target']
                
                # Forward pass
                if isinstance(model, InformerModel):
                    output = model(encoder_input, decoder_input)
                else:  # TimeSeriesTransformer
                    output = model(encoder_input, decoder_input)
                
                # Calculate loss (only on target variable)
                output_target = output[:, :, 0]  # Extract target predictions
                loss = criterion(output_target, target)
                
                loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                
                optimizer.step()
                epoch_loss += loss.item()
            
            if epoch % 10 == 0:
                avg_loss = epoch_loss / len(dataloader)
                # print(f"Epoch {epoch}, Average Loss: {avg_loss:.4f}")
        
        return model
    
    def _generate_transformer_forecast(
        self,
        model,
        encoder_input: np.ndarray,
        decoder_length: int,
        scaler,
        confidence_interval: bool,
        num_samples: int = 30,
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        """Generate transformer forecasts."""
        model.eval()
        
        # Prepare encoder input
        encoder_tensor = torch.FloatTensor(encoder_input).unsqueeze(0)
        
        # Prepare decoder input (start with last encoder point)
        decoder_input = np.zeros((decoder_length, encoder_input.shape[1]))
        decoder_input[0] = encoder_input[-1]  # Start with last known point
        decoder_tensor = torch.FloatTensor(decoder_input).unsqueeze(0)
        
        with torch.no_grad():
            if confidence_interval:
                # Generate multiple forecasts with dropout
                model.train()  # Enable dropout
                forecasts = []
                
                for _ in range(num_samples):
                    if isinstance(model, InformerModel):
                        forecast = model(encoder_tensor, decoder_tensor)
                    else:
                        forecast = model(encoder_tensor, decoder_tensor)
                    
                    forecast_np = forecast.squeeze().numpy()
                    if len(forecast_np.shape) > 1:
                        forecast_np = forecast_np[:, 0]  # Extract target predictions
                    forecasts.append(forecast_np)
                
                forecasts = np.array(forecasts)
                
                # Calculate statistics
                forecast_mean = np.mean(forecasts, axis=0)
                forecast_lower = np.percentile(forecasts, 5, axis=0)
                forecast_upper = np.percentile(forecasts, 95, axis=0)
                
                # Scale back to original range
                if scaler.n_features_in_ > 1:
                    dummy_array = np.zeros((len(forecast_mean), scaler.n_features_in_))
                    dummy_array[:, 0] = forecast_mean
                    forecast_scaled = scaler.inverse_transform(dummy_array)[:, 0]
                    
                    dummy_array[:, 0] = forecast_lower
                    forecast_lower_scaled = scaler.inverse_transform(dummy_array)[:, 0]
                    
                    dummy_array[:, 0] = forecast_upper
                    forecast_upper_scaled = scaler.inverse_transform(dummy_array)[:, 0]
                else:
                    forecast_scaled = scaler.inverse_transform(forecast_mean.reshape(-1, 1)).flatten()
                    forecast_lower_scaled = scaler.inverse_transform(forecast_lower.reshape(-1, 1)).flatten()
                    forecast_upper_scaled = scaler.inverse_transform(forecast_upper.reshape(-1, 1)).flatten()
                
                return forecast_scaled, forecast_lower_scaled, forecast_upper_scaled
            else:
                if isinstance(model, InformerModel):
                    forecast = model(encoder_tensor, decoder_tensor)
                else:
                    forecast = model(encoder_tensor, decoder_tensor)
                
                forecast_np = forecast.squeeze().numpy()
                if len(forecast_np.shape) > 1:
                    forecast_np = forecast_np[:, 0]  # Extract target predictions
                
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
