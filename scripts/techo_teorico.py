"""Techo teórico: Spearman si el modelo conociera el valor genético REAL de los padres (solo posible en sintéticos)."""
import warnings

import numpy as np
from scipy.stats import spearmanr

from horse_ai.features import construir_dataset
from horse_ai.modelo import dividir_por_tiempo
from horse_ai.synthetic import SynthConfig, generar

warnings.filterwarnings("ignore")
out = []
for seed in range(8):
    c, e, r = generar(SynthConfig(h2=0.35, seed=100 + seed))
    df = construir_dataset(c, e, r)
    _, te = dividir_por_tiempo(df)
    ix = c.set_index("id")
    mid = (ix.loc[te.caballo_id.map(ix.padre_id), "a_verdadero"].to_numpy() + ix.loc[te.caballo_id.map(ix.madre_id), "a_verdadero"].to_numpy()) / 2
    propio = ix.loc[te.caballo_id, "a_verdadero"].to_numpy()
    out.append((spearmanr(te.y, mid)[0], spearmanr(te.y, propio)[0]))
o = np.array(out).mean(axis=0)
print(f"Techo con pedigrí perfecto (promedio real de los padres): Spearman {o[0]:.3f}")
print(f"Techo si se conociera el valor genético del propio potro:   Spearman {o[1]:.3f}")
