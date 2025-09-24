from typing import Dict, Type

from .base import BaseModel
from .prophet_model import ProphetModel
from .xgboost_model import XGBoostModel
from .lstm_model import LSTMModel
from .ensemble_model import EnsembleModel
from .arima_model import ARIMAModel
from .exponential_smoothing_model import ExponentialSmoothingModel
from .multi_prophet_model import MultiProductProphetModel
from .deepar_model import DeepARModel
from .nbeats_model import NBeatsModel
from .rnn_lstm_gru_model import RNNLSTMGRUModel
from .tcn_model import TCNModel
from .transformer_model import TransformerModel


_REGISTRY: Dict[str, Type[BaseModel]] = {
    "prophet": ProphetModel,
    "xgboost": XGBoostModel,
    "lstm": LSTMModel,
    "ensemble": EnsembleModel,
    "arima": ARIMAModel,
    "exponential_smoothing": ExponentialSmoothingModel,
    "multi_prophet": MultiProductProphetModel,
    "deepar": DeepARModel,
    "nbeats": NBeatsModel,
    "rnn": RNNLSTMGRUModel,
    "tcn": TCNModel,
    "transformer": TransformerModel,
    "informer": TransformerModel,
}


def get_model(name: str) -> Type[BaseModel]:
    key = (name or "").lower()
    if key not in _REGISTRY:
        raise ValueError(f"Unknown model: {name}. Available: {', '.join(sorted(_REGISTRY.keys()))}")
    return _REGISTRY[key]


