"""Features genéticas de pedigrí SIN fuga de datos.

Para cada potro (unidad de entrenamiento) solo se usa información que existía
cuando nació / antes de que compitiera:
  - resultados propios de los padres y abuelos hasta el año de nacimiento del potro;
  - resultados de la progenie anterior de cada ancestro (nacida >= 3 años antes,
    que ya tuvo tiempo de competir), nunca del propio potro ni de sus hermanos
    nacidos después.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from .endogamia import coef_endogamia

K_ENCOGIMIENTO = 5  # "hijos virtuales" a promedio 0 para encoger medias con poca evidencia
LAG_PROGENIE = 3  # años mínimos entre el nacimiento de la progenie "evidencia" y el potro objetivo


def preparar_resultados(caballos: pd.DataFrame, eventos: pd.DataFrame, res: pd.DataFrame) -> pd.DataFrame:
    """Une fecha/nivel y calcula puntaje ajustado por nivel de evento."""
    r = res.merge(eventos[["evento_id", "fecha", "nivel"]], on="evento_id")
    r["anio"] = r.fecha.dt.year
    r["adj"] = r.puntaje - r.groupby("nivel").puntaje.transform("mean")
    return r


class _Indice:
    def __init__(self, caballos: pd.DataFrame, r: pd.DataFrame):
        self.c = caballos.set_index("id")
        self.propios = {h: g[["anio", "adj"]].to_numpy() for h, g in r.groupby("caballo_id")}
        self.progenie: dict[str, list[str]] = defaultdict(list)
        for hid, p, m in zip(caballos.id, caballos.padre_id, caballos.madre_id):
            if p is not None and not pd.isna(p):
                self.progenie[p].append(hid)
                self.progenie[m].append(hid)

    def propio(self, h, hasta_anio) -> tuple[float, int]:
        a = self.propios.get(h)
        if a is None:
            return np.nan, 0
        v = a[a[:, 0] <= hasta_anio, 1]
        return (float(v.mean()), len(v)) if len(v) else (np.nan, 0)

    def de_progenie(self, ancestro, anio_potro, excluir) -> tuple[float, int]:
        vals, n_h = [], 0
        for hijo in self.progenie.get(ancestro, []):
            if hijo == excluir or self.c.at[hijo, "anio_nac"] > anio_potro - LAG_PROGENIE:
                continue
            a = self.propios.get(hijo)
            if a is None:
                continue
            v = a[a[:, 0] <= anio_potro, 1]
            if len(v):
                vals.extend(v.tolist())
                n_h += 1
        return (float(np.mean(vals)), n_h) if vals else (np.nan, 0)


def crear_indice(caballos: pd.DataFrame, eventos: pd.DataFrame, res: pd.DataFrame) -> "_Indice":
    return _Indice(caballos, preparar_resultados(caballos, eventos, res))


def fila_features(ix: "_Indice", padre: str, madre: str, t: int, sexo: int = 1, excluir: str | None = None) -> dict:
    """Features de un potro (real o hipotético) nacido en el año `t` de `padre` x `madre`.

    `excluir` = id del propio potro, para no usar sus resultados cuando es un caso de entrenamiento.
    """
    pp, pm = ix.c.loc[padre], ix.c.loc[madre]
    f = dict(sexo=sexo, endogamia=coef_endogamia(ix.c, padre, madre))
    for tag, anc in (("padre", padre), ("madre", madre)):
        f[f"{tag}_propio"], f[f"{tag}_propio_n"] = ix.propio(anc, t)
        f[f"{tag}_prog"], f[f"{tag}_prog_n"] = ix.de_progenie(anc, t, excluir=excluir)
    for tag, parent in (("padre", pp), ("madre", pm)):
        for lado, aid in (("p", parent.padre_id), ("m", parent.madre_id)):
            k = f"ab_{tag[0]}{lado}"
            if aid is None or pd.isna(aid):
                f[f"{k}_propio"], f[f"{k}_prog"] = np.nan, np.nan
            else:
                f[f"{k}_propio"], _ = ix.propio(aid, t)
                f[f"{k}_prog"], _ = ix.de_progenie(aid, t, excluir=padre if tag == "padre" else madre)
    # Medias "encogidas" (empirical Bayes): con pocos hijos la media se acerca a 0 (promedio del nivel).
    # Un semental con 1 hijo brillante no debe pesar como uno con 40 hijos buenos.
    for tag in ("padre", "madre"):
        m, n = f[f"{tag}_prog"], f[f"{tag}_prog_n"]
        f[f"{tag}_prog_eb"] = 0.0 if pd.isna(m) else m * n / (n + K_ENCOGIMIENTO)
    f["indice_pedigri"] = 0.5 * (f["padre_prog_eb"] + f["madre_prog_eb"])
    return f


def construir_dataset(caballos: pd.DataFrame, eventos: pd.DataFrame, res: pd.DataFrame, min_resultados: int = 1) -> pd.DataFrame:
    """Una fila por potro con resultados: features de pedigrí + objetivo `y`."""
    r = preparar_resultados(caballos, eventos, res)
    ix = _Indice(caballos, r)
    y = r.groupby("caballo_id").adj.agg(y="mean", n_res="count")
    y = y[y.n_res >= min_resultados]

    filas = []
    for hid, row in y.iterrows():
        h = ix.c.loc[hid]
        if pd.isna(h.padre_id):
            continue
        t = int(h.anio_nac)
        f = dict(caballo_id=hid, padre_id=h.padre_id, anio_nac=t, y=row.y, n_res=int(row.n_res))
        f.update(fila_features(ix, h.padre_id, h.madre_id, t, sexo=int(h.sexo == "M"), excluir=hid))
        filas.append(f)
    return pd.DataFrame(filas)


def columnas_features(df: pd.DataFrame) -> list[str]:
    excluir = {"caballo_id", "padre_id", "y", "n_res", "anio_nac"}
    return [c for c in df.columns if c not in excluir]
