"""Repite la validación con varias semillas (datos sintéticos distintos) para ver cuánto es suerte."""
import warnings

import numpy as np
import pandas as pd

from horse_ai.features import construir_dataset
from horse_ai.modelo import dividir_por_padre, dividir_por_tiempo, evaluar
from horse_ai.synthetic import SynthConfig, generar

warnings.filterwarnings("ignore")
filas = []
for seed in range(8):
    c, e, r = generar(SynthConfig(h2=0.35, seed=100 + seed))
    df = construir_dataset(c, e, r)
    for nombre, split in (("tiempo", dividir_por_tiempo), ("linea_paterna", dividir_por_padre)):
        m, _ = evaluar(*split(df))
        for modelo, v in m.items():
            filas.append(dict(split=nombre, modelo=modelo, seed=seed, rmse=v["rmse"], spearman=v["spearman"]))
d = pd.DataFrame(filas)
res = d.groupby(["split", "modelo"]).agg(rmse=("rmse", "mean"), rmse_sd=("rmse", "std"), spearman=("spearman", "mean"), spearman_sd=("spearman", "std")).round(3)
print(res.to_string())
