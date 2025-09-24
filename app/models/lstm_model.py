from typing import Any, Dict, Tuple
import warnings

import numpy as np
import pandas as pd

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.optimizers import Adam
    from sklearn.preprocessing import MinMaxScaler
    tf.get_logger().setLevel('ERROR')  # Suppress TensorFlow warnings
    warnings.filterwarnings('ignore', category=UserWarning)
except Exception:  # pragma: no cover
    tf = None
    Sequential = None
    LSTM = None
    Dense = None
    Dropout = None
    Adam = None
    MinMaxScaler = None

from .base import BaseModel


class LSTMModel(BaseModel):
    """LSTM-based time series forecasting model.
    
    Uses TensorFlow/Keras to build and train an LSTM neural network
    for time series prediction with support for external features.
    """

    def __init__(self):
        self.model = None
        self.scaler_y = None
        self.scaler_x = None
        self.sequence_length = 60  # Default lookback window
        self.is_trained = False

    def _check_dependencies(self):
        """Check if TensorFlow is available."""
        if tf is None:
            raise RuntimeError("tensorflow is not installed. Please install: pip install tensorflow>=2.12.0")

    def _create_sequences(self, data: np.ndarray, feature_data: np.ndarray = None) -> Tuple[np.ndarray, np.ndarray]:
        """Create sequences for LSTM training.
        
        Args:
            data: Target variable data (y values)
            feature_data: External features data (optional)
            
        Returns:
            X: Input sequences, y: Target values
        """
        X, y = [], []
        
        for i in range(self.sequence_length, len(data)):
            # Target sequence (lookback window)
            target_seq = data[i-self.sequence_length:i]
            
            if feature_data is not None:
                # Combine target sequence with features at current timestep
                features_at_i = feature_data[i]
                # Reshape and repeat features for the sequence
                features_seq = np.tile(features_at_i, (self.sequence_length, 1))
                sequence = np.column_stack([target_seq.reshape(-1, 1), features_seq])
            else:
                sequence = target_seq.reshape(-1, 1)
            
            X.append(sequence)
            y.append(data[i])
        
        return np.array(X), np.array(y)

    def _build_model(self, input_shape: Tuple[int, int]) -> Sequential:
        """Build LSTM model architecture."""
        model = Sequential([
            LSTM(50, return_sequences=True, input_shape=input_shape),
            Dropout(0.2),
            LSTM(50, return_sequences=True),
            Dropout(0.2),
            LSTM(50, return_sequences=False),
            Dropout(0.2),
            Dense(25),
            Dense(1)
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae']
        )
        
        return model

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
        
        # Update sequence length from params
        self.sequence_length = model_params.get("sequence_length", 60)
        
        # Prepare data
        y_data = df["y"].astype(float).to_numpy()
        
        # Check minimum data requirement
        min_required = max(100, self.sequence_length + 30)
        if len(y_data) < min_required:
            raise ValueError(f"LSTM requires at least {min_required} data points. You provided {len(y_data)}.")
        
        # Prepare feature data if available
        feature_data = None
        n_features = 0
        if feature_columns:
            available_features = [col for col in feature_columns if col in df.columns]
            if available_features:
                feature_data = df[available_features].astype(float).to_numpy()
                n_features = len(available_features)
        
        # Scale the data
        self.scaler_y = MinMaxScaler()
        y_scaled = self.scaler_y.fit_transform(y_data.reshape(-1, 1)).flatten()
        
        if feature_data is not None:
            self.scaler_x = MinMaxScaler()
            feature_data_scaled = self.scaler_x.fit_transform(feature_data)
        else:
            feature_data_scaled = None
        
        # Create sequences
        X, y = self._create_sequences(y_scaled, feature_data_scaled)
        
        if len(X) == 0:
            raise ValueError(f"Not enough data to create sequences with length {self.sequence_length}")
        
        # Build and train model
        input_shape = (self.sequence_length, 1 + n_features)
        self.model = self._build_model(input_shape)
        
        # Training parameters
        epochs = model_params.get("epochs", 50)
        batch_size = model_params.get("batch_size", 32)
        validation_split = model_params.get("validation_split", 0.2)
        
        # Train the model
        history = self.model.fit(
            X, y,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            verbose=0,
            shuffle=False  # Important for time series
        )
        
        self.is_trained = True
        
        # Generate predictions
        predictions = []
        current_sequence = y_scaled[-self.sequence_length:].copy()
        
        # Get last feature values for future predictions
        last_features = None
        if feature_data_scaled is not None:
            last_features = feature_data_scaled[-1]  # Use last known feature values
        
        for _ in range(horizon):
            # Prepare input sequence
            if feature_data_scaled is not None:
                # Combine sequence with features
                features_seq = np.tile(last_features, (self.sequence_length, 1))
                input_seq = np.column_stack([current_sequence.reshape(-1, 1), features_seq])
            else:
                input_seq = current_sequence.reshape(-1, 1)
            
            input_seq = input_seq.reshape(1, self.sequence_length, -1)
            
            # Make prediction
            pred_scaled = self.model.predict(input_seq, verbose=0)[0, 0]
            predictions.append(pred_scaled)
            
            # Update sequence for next prediction
            current_sequence = np.roll(current_sequence, -1)
            current_sequence[-1] = pred_scaled
        
        # Inverse transform predictions
        predictions_array = np.array(predictions).reshape(-1, 1)
        predictions_original = self.scaler_y.inverse_transform(predictions_array).flatten()
        
        # Generate future dates
        last_ds = pd.to_datetime(df["ds"].iloc[-1])
        future_index = pd.date_range(last_ds, periods=horizon + 1, freq=freq, inclusive="right")
        
        # Prepare result
        result = {
            "ds": future_index.tolist(),
            "yhat": [float(pred) for pred in predictions_original],
            "model_info": {
                "name": "lstm",
                "features_used": feature_columns,
                "sequence_length": self.sequence_length,
                "training_loss": float(history.history['loss'][-1]),
                "validation_loss": float(history.history.get('val_loss', [0])[-1]) if 'val_loss' in history.history else None,
            },
        }
        
        # Add confidence intervals if requested (simple approach using prediction variance)
        if confidence_interval:
            # Calculate prediction uncertainty based on training loss
            std_error = np.sqrt(history.history['loss'][-1])
            confidence_factor = 1.96  # 95% confidence interval
            
            yhat_lower = [float(pred - confidence_factor * std_error) for pred in predictions_original]
            yhat_upper = [float(pred + confidence_factor * std_error) for pred in predictions_original]
            
            result["yhat_lower"] = yhat_lower
            result["yhat_upper"] = yhat_upper
        
        return result


