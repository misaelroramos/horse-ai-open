"""BLUP de modelo animal: el estándar de la genética de cría animal.

    y_i = mu + a_i + e_i,   a ~ N(0, A * s2_a),   e ~ N(0, s2_e / n_i)

`A` es la matriz de parentesco de TODO el pedigrí. Se resuelven las ecuaciones del modelo mixto de Henderson
usando A^{-1} (reglas de Quaas, asumiendo endogamia F=0 de los padres: aproximación estándar para pedigríes poco cerrados).
Con alpha = s2_e / s2_a = (1 - h2) / h2.

Ventaja sobre las features de padre/abuelos: usa información de TODOS los parientes (hermanos, tíos, primos...)
con el peso correcto, y devuelve el valor genético estimado (EBV) de cualquier caballo, incluso uno sin resultados.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import spsolve


def inversa_parentesco(caballos: pd.DataFrame) -> tuple[sparse.csc_matrix, dict[str, int]]:
    idx = {h: i for i, h in enumerate(caballos.id)}
    n = len(idx)
    f, c, v = [], [], []

    def add(i, j, x):
        f.append(i), c.append(j), v.append(x)

    for hid, p, m in zip(caballos.id, caballos.padre_id, caballos.madre_id):
        i = idx[hid]
        s = idx.get(p) if p is not None and not pd.isna(p) else None
        d = idx.get(m) if m is not None and not pd.isna(m) else None
        if s is not None and d is not None:
            add(i, i, 2.0); add(i, s, -1.0); add(s, i, -1.0); add(i, d, -1.0); add(d, i, -1.0)
            add(s, s, 0.5); add(d, d, 0.5); add(s, d, 0.5); add(d, s, 0.5)
        elif s is not None or d is not None:
            q = s if s is not None else d
            add(i, i, 4 / 3); add(i, q, -2 / 3); add(q, i, -2 / 3); add(q, q, 1 / 3)
        else:
            add(i, i, 1.0)
    return sparse.coo_matrix((v, (f, c)), shape=(n, n)).tocsc(), idx


def ajustar_blup(caballos: pd.DataFrame, y: pd.Series, n_res: pd.Series, h2: float = 0.35) -> pd.Series:
    """Devuelve el EBV de todos los caballos del pedigrí.

    `y`: desempeño medio por caballo (índice = id), `n_res`: nº de resultados (pesa más quien tiene más).
    Los caballos sin fenotipo (fundadores, potros a predecir) reciben EBV por parentesco.
    """
    ainv, idx = inversa_parentesco(caballos)
    n = len(idx)
    alpha = (1 - h2) / h2
    obs = [idx[h] for h in y.index if h in idx]
    yy = y.loc[[caballos.id.iloc[i] for i in obs]].to_numpy()
    w = n_res.loc[[caballos.id.iloc[i] for i in obs]].to_numpy().astype(float)

    # Z' W Z + alpha A^-1  (bloque a-a);  1' W Z (mu-a);  1' W 1 (mu-mu)
    zwz = sparse.coo_matrix((w, (obs, obs)), shape=(n, n)).tocsc()
    mu_a = sparse.csc_matrix((w, (np.zeros(len(obs), dtype=int), obs)), shape=(1, n))
    lhs = sparse.bmat([[sparse.csc_matrix([[w.sum()]]), mu_a], [mu_a.T, zwz + alpha * ainv]], format="csc")
    rhs = np.zeros(n + 1)
    rhs[0] = (w * yy).sum()
    np.add.at(rhs, np.array(obs) + 1, w * yy)
    sol = spsolve(lhs, rhs)
    return pd.Series(sol[1:], index=caballos.id.to_numpy())
