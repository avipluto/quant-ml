"""Scoring models. Each maps the ranked feature matrix to a score; higher = expected to outperform."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from quantml.config import LGBMParams


class LightGBMModel:
    """Gradient-boosted trees regressing the cross-sectional rank of the forward return."""

    name = "lightgbm"
    trainable = True

    def __init__(self, params: LGBMParams, seed: int = 0):
        self.params = params
        self.seed = seed
        self.model = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> LightGBMModel:
        import lightgbm as lgb

        self.model = lgb.LGBMRegressor(
            **dataclasses.asdict(self.params),
            random_state=self.seed,
            deterministic=True,
            force_row_wise=True,
            n_jobs=1,
            verbose=-1,
        )
        self.model.fit(X.to_numpy(), y.to_numpy())
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X.to_numpy())

    def feature_importance(self, names: list[str]) -> pd.Series:
        gain = self.model.booster_.feature_importance(importance_type="gain")
        return pd.Series(gain, index=names)


class RidgeModel:
    """Linear baseline on the same ranked features and target."""

    name = "ridge"
    trainable = True

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.model = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> RidgeModel:
        from sklearn.linear_model import Ridge

        self.model = Ridge(alpha=self.alpha).fit(X.to_numpy(), y.to_numpy())
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X.to_numpy())


class FactorModel:
    """A single hand-picked feature used as the score (e.g. 12-1 momentum). Nothing is fitted."""

    trainable = False

    def __init__(self, feature: str, sign: float = 1.0, name: str | None = None):
        self.feature = feature
        self.sign = sign
        self.name = name or feature

    def fit(self, X: pd.DataFrame, y: pd.Series) -> FactorModel:
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.sign * X[self.feature].to_numpy()
