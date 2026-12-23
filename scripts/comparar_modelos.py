"""Compara modelos supervisados (8 semillas, 2 tipos de split). Datos sintéticos."""
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from horse_ai.features import columnas_features, construir_dataset
from horse_ai.modelo import dividir_por_padre, dividir_por_tiempo, metricas
from horse_ai.synthetic import SynthConfig, generar

warnings.filterwarnings("ignore")
NUEVAS = ("_eb", "indice_pedigri")


def modelos():
    return {
        "ridge": lambda: make_pipeline(SimpleImputer(add_indicator=True), StandardScaler(), RidgeCV(alphas=np.logspace(-1, 3, 15))),
        "random_forest": lambda: make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                               RandomForestRegressor(300, min_samples_leaf=15, max_features=0.5, n_jobs=-1, random_state=0)),
        "hist_gb": lambda: HistGradientBoostingRegressor(max_depth=3, learning_rate=0.04, max_iter=250, min_samples_leaf=25, l2_regularization=5.0, random_state=0),
        "xgboost": lambda: XGBRegressor(n_estimators=400, learning_rate=0.03, max_depth=3, min_child_weight=5, subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, random_state=0),
    }


def ajustar_predecir(nombre, fab, tr, te, cols):
    m = fab()
    w = np.sqrt(tr.n_res.to_numpy())
    if nombre in ("ridge", "random_forest"):
        paso = m.steps[-1][0]
        m.fit(tr[cols], tr.y, **{f"{paso}__sample_weight": w})
    else:
        m.fit(tr[cols], tr.y, sample_weight=w)
    return m.predict(te[cols])


filas = []
for seed in range(8):
    c, e, r = generar(SynthConfig(h2=0.35, seed=100 + seed))
    df = construir_dataset(c, e, r)
    todas = columnas_features(df)
    viejas = [x for x in todas if not any(t in x for t in NUEVAS)]
    for sname, split in (("tiempo", dividir_por_tiempo), ("linea_paterna", dividir_por_padre)):
        tr, te = split(df)
        preds = {}
        for nombre, fab in modelos().items():
            for fs, cols in (("base", viejas), ("+eb", todas)):
                p = ajustar_predecir(nombre, fab, tr, te, cols)
                preds[f"{nombre}|{fs}"] = p
                filas.append(dict(split=sname, modelo=nombre, feats=fs, seed=seed, **metricas(te.y, p)))
        ens = np.mean([preds[f"{n}|+eb"] for n in ("ridge", "hist_gb", "xgboost")], axis=0)
        filas.append(dict(split=sname, modelo="ensamble(ridge+hgb+xgb)", feats="+eb", seed=seed, **metricas(te.y, ens)))
d = pd.DataFrame(filas)
t = d.groupby(["split", "modelo", "feats"]).agg(rmse=("rmse", "mean"), spearman=("spearman", "mean"), sp_sd=("spearman", "std")).round(3)
print(t.to_string())
