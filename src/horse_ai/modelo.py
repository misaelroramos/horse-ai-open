"""Líneas base y XGBoost para predecir el desempeño de un potro desde su pedigrí."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from xgboost import XGBRegressor

from .features import columnas_features


def dividir_por_tiempo(df: pd.DataFrame, frac_test: float = 0.3):
    """Test = los potros más recientes. Nunca partición aleatoria."""
    corte = df.anio_nac.quantile(1 - frac_test)
    return df[df.anio_nac < corte].copy(), df[df.anio_nac >= corte].copy()


def metricas(y, pred) -> dict:
    ok = ~np.isnan(pred)
    y, pred = np.asarray(y)[ok], np.asarray(pred)[ok]
    return dict(
        rmse=float(np.sqrt(np.mean((y - pred) ** 2))),
        spearman=float(spearmanr(y, pred)[0]) if len(y) > 2 else np.nan,
        n=int(len(y)),
    )


def linea_base_progenie(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Índice clásico: media de la progenie previa de padre y madre (regresada al promedio).

    pred = mu + b * (promedio de [padre_prog, madre_prog] - mu), con b por regresión simple en train.
    """
    def idx(d):
        return d[["padre_prog", "madre_prog"]].mean(axis=1)

    mu = train.y.mean()
    tr = pd.DataFrame({"x": idx(train), "y": train.y}).dropna()
    b = np.polyfit(tr.x, tr.y, 1)[0] if len(tr) > 10 else 0.0
    return (mu + b * (idx(test) - mu)).to_numpy()


def entrenar_xgb(train: pd.DataFrame, test: pd.DataFrame, seed: int = 0):
    cols = columnas_features(train)
    # Más peso a potros con más carreras: su promedio es menos ruidoso.
    m = XGBRegressor(
        n_estimators=400, learning_rate=0.03, max_depth=3, min_child_weight=5,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, random_state=seed,
    )
    m.fit(train[cols], train.y, sample_weight=np.sqrt(train.n_res))
    return m, cols, m.predict(test[cols])


def evaluar(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    mu = train.y.mean()
    out = {"promedio_global": metricas(test.y, np.full(len(test), mu))}
    out["base_progenie"] = metricas(test.y, linea_base_progenie(train, test))
    m, cols, pred = entrenar_xgb(train, test)
    out["xgboost"] = metricas(test.y, pred)
    imp = pd.Series(m.feature_importances_, index=cols).sort_values(ascending=False)
    return out, imp


def dividir_por_padre(df: pd.DataFrame, frac_test: float = 0.3, seed: int = 0):
    """Test = potros de sementales que el modelo NUNCA vio en train (generalización a líneas nuevas)."""
    rng = np.random.default_rng(seed)
    padres = df.padre_id.unique()
    test_p = set(rng.choice(padres, size=int(len(padres) * frac_test), replace=False))
    m = df.padre_id.isin(test_p)
    return df[~m].copy(), df[m].copy()


def entrenar_intervalos(train: pd.DataFrame, test: pd.DataFrame, cuantiles=(0.1, 0.5, 0.9), seed: int = 0):
    """XGBoost con pérdida de cuantiles: devuelve [q10, q50, q90] por potro."""
    cols = columnas_features(train)
    m = XGBRegressor(
        objective="reg:quantileerror", quantile_alpha=list(cuantiles),
        n_estimators=300, learning_rate=0.03, max_depth=3, min_child_weight=5,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, random_state=seed,
    )
    m.fit(train[cols], train.y)
    q = np.sort(m.predict(test[cols]), axis=1)
    return q


def cobertura(y, q) -> dict:
    """Un intervalo 80 % bien calibrado debería cubrir ~0.80 de los casos."""
    y = np.asarray(y)
    return dict(cobertura_80=float(np.mean((y >= q[:, 0]) & (y <= q[:, -1]))), ancho_medio=float(np.mean(q[:, -1] - q[:, 0])))


class ModeloCruces:
    """Cuantiles XGBoost + calibración conformal (CQR, Romano et al. 2019).

    1. Se entrena el modelo de cuantiles (q10, q50, q90) con la parte antigua de `train`.
    2. Con la parte más reciente (calibración) se mide cuánto se equivoca el intervalo.
    3. Se ensancha el intervalo lo justo para que cubra la fracción deseada.
    Garantía: cobertura >= 1-alpha en promedio, si los datos nuevos se parecen a los de calibración.
    """

    def __init__(self, alpha: float = 0.2, frac_calibracion: float = 0.25, seed: int = 0):
        self.alpha, self.frac_cal, self.seed = alpha, frac_calibracion, seed

    def entrenar(self, df: pd.DataFrame) -> "ModeloCruces":
        self.cols = columnas_features(df)
        corte = df.anio_nac.quantile(1 - self.frac_cal)
        tr, cal = df[df.anio_nac < corte], df[df.anio_nac >= corte]
        self.m = XGBRegressor(
            objective="reg:quantileerror", quantile_alpha=[self.alpha / 2, 0.5, 1 - self.alpha / 2],
            n_estimators=300, learning_rate=0.03, max_depth=3, min_child_weight=5,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, random_state=self.seed,
        )
        self.m.fit(tr[self.cols], tr.y)
        q = np.sort(self.m.predict(cal[self.cols]), axis=1)
        e = np.maximum(q[:, 0] - cal.y.to_numpy(), cal.y.to_numpy() - q[:, -1])
        n = len(e)
        nivel = min(1.0, np.ceil((n + 1) * (1 - self.alpha)) / n)
        self.ajuste = float(np.quantile(e, nivel))
        return self

    def predecir(self, X: pd.DataFrame) -> pd.DataFrame:
        q = np.sort(self.m.predict(X[self.cols]), axis=1)
        return pd.DataFrame({"inferior": q[:, 0] - self.ajuste, "mediana": q[:, 1], "superior": q[:, 2] + self.ajuste}, index=X.index)
