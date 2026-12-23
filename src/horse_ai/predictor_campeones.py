"""Probabilidad de que la cría de un cruce sea campeona, aprendida de los resultados de ferias.

Unidad: un caballo en una temporada de ferias (2025, 2026, ...). Etiqueta: 1 si esa temporada ganó algún
título de campeón (GC, GCR, C, CJ, GCM, ...). Como la base solo trae caballos que quedaron entre los
primeros de su categoría, la probabilidad es P(campeón | la cría llega a puesto en ferias), no la
probabilidad para cualquier potro nacido.

Las variables salen solo del pedigrí y de cómo les fue a los parientes, nunca del propio caballo:
- tasa de campeones de los hijos del padre, de las nietas/nietos del abuelo materno, del nick
  padre x abuelo materno y de los otros hijos de la madre (encogidas hacia el promedio, para que
  un semental con 2 hijos no pese como uno con 200),
- cuántos hijos tiene cada uno en pista,
- la consanguinidad F de la cría y el andar.

Validación honesta: el modelo se entrena con la temporada 2025 y se mide en 2026, con las variables de 2026
calculadas solo con 2025. Para entrenar, las tasas de cada caballo salen de otros caballos (pliegues), así
su propio resultado nunca se cuela en sus variables.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from xgboost import XGBClassifier

from .endogamia import coef_endogamia

TITULOS_CAMPEON = {"GC", "GCR", "C", "CR", "CJ", "CJR", "GCM", "GCRM", "GCMR", "GCMP"}
# Consanguinidad: se descarta desde F 0,25 (hermanos, padre x hija); entre 0,125 y 0,25 va con aviso.
F_DESCARTE = 0.25
F_AVISO = 0.125
GRUPOS = ("padre", "abuelo_materno", "nick", "madre")
ANDARES = ("P1", "P2", "P3", "P4")
PESO_PRIOR = 10.0   # cuántas temporadas "promedio" se suman a cada grupo al encoger su tasa


def temporadas(resultados: pd.DataFrame, ferias: pd.DataFrame, pedigri: pd.DataFrame) -> pd.DataFrame:
    """Una fila por caballo y temporada, con su padre, madre, abuelo materno y si fue campeón."""
    r = resultados.merge(ferias[["feria_id", "temporada"]], on="feria_id", how="left")
    r = r[r.ejemplar_id.notna() & r.temporada.notna()].copy()
    r["campeon"] = r.premio.isin(TITULOS_CAMPEON).astype(int)
    t = (r.groupby(["ejemplar_id", "temporada"])
          .agg(campeon=("campeon", "max"), andar=("andar", lambda s: s.mode().iat[0] if s.notna().any() else None))
          .reset_index())
    return _con_parientes(t.rename(columns={"ejemplar_id": "id"}), pedigri)


def _con_parientes(t: pd.DataFrame, pedigri: pd.DataFrame) -> pd.DataFrame:
    p = pedigri.set_index("id")
    t = t.copy()
    t["padre"] = t["id"].map(p.padre_id) if "padre" not in t else t["padre"]
    t["madre"] = t["id"].map(p.madre_id) if "madre" not in t else t["madre"]
    t["abuelo_materno"] = t.madre.map(p.padre_id)
    t["nick"] = np.where(t.padre.notna() & t.abuelo_materno.notna(),
                         t.padre.astype(str) + " | " + t.abuelo_materno.astype(str), None)
    return t


def variables(objetivo: pd.DataFrame, historia: pd.DataFrame, pedigri: pd.DataFrame) -> pd.DataFrame:
    """Variables de cada fila de `objetivo` (columnas padre, madre, abuelo_materno, nick, andar; id opcional),
    calculadas con las temporadas de `historia`. Si el caballo de `objetivo` está en `historia`, su propio
    historial se descuenta de las tasas de sus parientes."""
    mu = historia.campeon.mean()
    out = pd.DataFrame(index=objetivo.index)
    propio = (historia.groupby("id").agg(n=("campeon", "size"), c=("campeon", "sum"))
              if "id" in objetivo else None)
    for g in GRUPOS:
        tot = historia.dropna(subset=[g]).groupby(g).agg(n=("campeon", "size"), c=("campeon", "sum"))
        n = objetivo[g].map(tot.n).fillna(0.0)
        c = objetivo[g].map(tot.c).fillna(0.0)
        if propio is not None:
            mismo = objetivo[g].notna()
            n = n - (objetivo.id.map(propio.n).fillna(0) * mismo)
            c = c - (objetivo.id.map(propio.c).fillna(0) * mismo)
        out[f"tasa_{g}"] = (c + PESO_PRIOR * mu) / (n + PESO_PRIOR)
        out[f"log_n_{g}"] = np.log1p(n.clip(lower=0))
    c_ped = pedigri.set_index("id")[["padre_id", "madre_id"]]
    pares = objetivo[["padre", "madre"]].dropna().drop_duplicates()
    f = {(s, d): coef_endogamia(c_ped, s, d) for s, d in pares.itertuples(index=False)}
    out["F"] = [f.get((s, d), 0.0) for s, d in zip(objetivo.padre, objetivo.madre)]
    for a in ANDARES:
        out[f"andar_{a}"] = (objetivo.andar == a).astype(float)
    return out


def variables_fuera_de_pliegue(temp: pd.DataFrame, pedigri: pd.DataFrame, pliegues: int = 5,
                               semilla: int = 0) -> pd.DataFrame:
    """Variables para entrenar: cada caballo recibe tasas calculadas con los OTROS pliegues de caballos.

    Si se usara el resto de la misma tabla quitando solo al caballo, su propia etiqueta movería su tasa
    (un campeón baja la tasa de su grupo al salir) y el modelo aprendería ese truco en vez del pedigrí.
    """
    temp = temp.reset_index(drop=True)
    ids = temp.id.unique()
    pliegue = dict(zip(ids, np.random.default_rng(semilla).permutation(len(ids)) % pliegues))
    k = temp.id.map(pliegue)
    partes = [variables(temp[k == i], temp[k != i], pedigri) for i in range(pliegues)]
    return pd.concat(partes).loc[temp.index]


def nuevo_modelo(semilla: int = 0):
    """Árboles poco profundos y lentos: con ~1.500 temporadas por año, más capacidad sobreajusta."""
    arboles = XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
                            colsample_bytree=0.8, min_child_weight=5, random_state=semilla)
    # Los árboles exageran las probabilidades altas; una sigmoide ajustada por validación cruzada las corrige.
    return CalibratedClassifierCV(arboles, method="sigmoid", cv=5)


def metricas(y, p) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    orden = np.argsort(-p)
    top = orden[: max(1, len(p) // 10)]
    return dict(n=int(len(y)), campeones=int(y.sum()), tasa_base=float(y.mean()),
                auc=float(roc_auc_score(y, p)), log_loss=float(log_loss(y, p)),
                brier=float(brier_score_loss(y, p)), tasa_top10=float(y[top].mean()))


@dataclass
class Validacion:
    modelo: object
    metricas_modelo: dict
    metricas_solo_padre: dict
    metricas_promedio: dict
    calibracion: pd.DataFrame
    importancia: pd.Series


def validar(temp: pd.DataFrame, pedigri: pd.DataFrame, entreno: int = 2025, prueba: int = 2026) -> Validacion:
    """Entrena con `entreno` y mide en `prueba`, con variables calculadas solo con `entreno`."""
    hist = temp[temp.temporada == entreno]
    tr = hist.reset_index(drop=True)
    te = temp[temp.temporada == prueba].reset_index(drop=True)
    xtr, xte = variables_fuera_de_pliegue(tr, pedigri), variables(te, hist, pedigri)
    m = nuevo_modelo().fit(xtr, tr.campeon)
    p = m.predict_proba(xte)[:, 1]
    solo_padre = xte.tasa_padre.to_numpy()
    cal = (pd.DataFrame(dict(p=p, y=te.campeon))
           .assign(grupo=lambda d: pd.qcut(d.p.rank(method="first"), 5, labels=False) + 1)
           .groupby("grupo").agg(prob_media=("p", "mean"), campeones_reales=("y", "mean"), n=("y", "size")))
    coef = pd.Series(np.mean([c.estimator.feature_importances_ for c in m.calibrated_classifiers_], axis=0),
                     index=xtr.columns).sort_values(ascending=False)
    return Validacion(m, metricas(te.campeon, p), metricas(te.campeon, solo_padre),
                      metricas(te.campeon, np.full(len(te), tr.campeon.mean())), cal, coef)


def entrenar(temp: pd.DataFrame, pedigri: pd.DataFrame):
    """Modelo final con todas las temporadas (para puntuar cruces que todavía no han nacido)."""
    temp = temp.reset_index(drop=True)
    return nuevo_modelo().fit(variables_fuera_de_pliegue(temp, pedigri), temp.campeon.to_numpy())


def puntuar_cruces(cruces: pd.DataFrame, temp: pd.DataFrame, pedigri: pd.DataFrame, modelo) -> pd.DataFrame:
    """`cruces` con columnas semental, yegua (ids) y andar -> probabilidad de campeón y aviso por F."""
    obj = _con_parientes(pd.DataFrame(dict(padre=cruces.semental.to_numpy(), madre=cruces.yegua.to_numpy(),
                                           andar=cruces.andar.to_numpy())), pedigri)
    x = variables(obj, temp, pedigri)
    out = cruces.reset_index(drop=True).copy()
    out["prob_campeon"] = modelo.predict_proba(x)[:, 1]
    out["F"] = x.F.to_numpy()
    out["alerta_F"] = np.where(out.F >= F_DESCARTE, "descartar", np.where(out.F >= F_AVISO, "aviso", "ok"))
    return out
