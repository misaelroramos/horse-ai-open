"""BLUP vs Ridge vs XGBoost, 8 semillas. El BLUP se evalúa sin ver el fenotipo de los potros de test.

Honestidad: se prueba con h2 CORRECTO (0.35) y con h2 MAL ESPECIFICADO (0.15 y 0.60),
porque con datos reales la heredabilidad no se conoce y hay que estimarla.
"""
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from horse_ai.blup import ajustar_blup
from horse_ai.features import columnas_features, construir_dataset, preparar_resultados
from horse_ai.modelo import dividir_por_padre, dividir_por_tiempo, metricas
from horse_ai.synthetic import SynthConfig, generar

warnings.filterwarnings("ignore")
filas = []
for seed in range(8):
    c, e, r = generar(SynthConfig(h2=0.35, seed=100 + seed))
    df = construir_dataset(c, e, r)
    rp = preparar_resultados(c, e, r)
    cols = columnas_features(df)
    corte = df.anio_nac.quantile(0.7)
    for sname, split in (("tiempo", dividir_por_tiempo), ("linea_paterna", dividir_por_padre)):
        tr, te = split(df)
        # Fenotipos disponibles para BLUP: solo potros de train (y, en split temporal, solo resultados hasta el corte)
        r_ok = rp[rp.caballo_id.isin(tr.caballo_id)]
        if sname == "tiempo":
            r_ok = r_ok[r_ok.anio <= int(corte)]
        else:
            # Anti-fuga: los descendientes de un potro de test revelarían su valor genético (hijos nacen DESPUÉS).
            desc = set(te.caballo_id)
            for hid, pa, ma in zip(c.id, c.padre_id, c.madre_id):  # el pedigrí está ordenado: padres antes que hijos
                if pa in desc or ma in desc:
                    desc.add(hid)
            r_ok = r_ok[~r_ok.caballo_id.isin(desc)]
        g = r_ok.groupby("caballo_id").adj.agg(["mean", "count"])
        for h2 in (0.15, 0.35, 0.60):
            ebv = ajustar_blup(c, g["mean"], g["count"], h2=h2)
            p = ebv.loc[te.caballo_id].to_numpy()
            filas.append(dict(split=sname, modelo=f"blup(h2={h2})", seed=seed, **metricas(te.y, p + g["mean"].mean())))
        w = np.sqrt(tr.n_res.to_numpy())
        rid = make_pipeline(SimpleImputer(add_indicator=True), StandardScaler(), RidgeCV(alphas=np.logspace(-1, 3, 15)))
        rid.fit(tr[cols], tr.y, ridgecv__sample_weight=w)
        filas.append(dict(split=sname, modelo="ridge", seed=seed, **metricas(te.y, rid.predict(te[cols]))))
        xg = XGBRegressor(n_estimators=400, learning_rate=0.03, max_depth=3, min_child_weight=5, subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, random_state=0)
        xg.fit(tr[cols], tr.y, sample_weight=w)
        filas.append(dict(split=sname, modelo="xgboost", seed=seed, **metricas(te.y, xg.predict(te[cols]))))
d = pd.DataFrame(filas)
print(d.groupby(["split", "modelo"]).agg(rmse=("rmse", "mean"), spearman=("spearman", "mean"), sp_sd=("spearman", "std")).round(3).to_string())
