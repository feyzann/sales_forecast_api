from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict

import pandas as pd


class BaseModel(ABC):
    """Base interface for forecasting models."""

    @abstractmethod
    def predict(
        self,
        df: pd.DataFrame,
        horizon: int,
        freq: str,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Train/fit on historical df and return forecast.

        Returns a dict with keys: 'ds' (list-like), 'yhat' (list-like),
        optional 'yhat_lower', 'yhat_upper', and 'model_info'.
        """
        raise NotImplementedError


