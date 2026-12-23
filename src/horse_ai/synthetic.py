"""Generador sintético de pedigrí y resultados con heredabilidad conocida.

Modelo animal aditivo: a_hijo = (a_padre + a_madre)/2 + e_mendeliano,
con Var(e_mendeliano) = Var_a/2 * (1 - F_prom). Se ignora la endogamia en la
varianza (aprox.) y se deja un término fijo; basta para validar el pipeline.

El desempeño observado en un evento es:
    puntaje = mu_modalidad + a_caballo + efecto_edad + efecto_nivel + ruido
con h2 = Var_a / (Var_a + Var_ruido) conocida, de modo que un modelo correcto
debe recuperar una correlación genética esperada ~ sqrt(h2).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class SynthConfig:
    n_fundadores_machos: int = 40
    n_fundadoras_hembras: int = 200
    n_generaciones: int = 20  # años de cohortes (nacimientos anuales)
    crias_por_generacion: int = 100  # nacimientos por año
    h2: float = 0.35  # heredabilidad del puntaje de trocha
    var_total: float = 1.0
    anio_inicio: int = 2005
    competencias_por_caballo: tuple[int, int] = (1, 5)
    prop_compite: float = 0.8
    modalidad: str = "trocha"
    seed: int = 42


def _id(i: int) -> str:
    return f"H{i:06d}"


def generar(cfg: SynthConfig | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Devuelve (caballos, eventos, resultados).

    caballos: id, sexo, anio_nac, padre_id, madre_id, criadero, a_verdadero
    eventos:  evento_id, fecha, nivel, modalidad
    resultados: caballo_id, evento_id, edad, puntaje, puesto, n_competidores
    """
    cfg = cfg or SynthConfig()
    rng = np.random.default_rng(cfg.seed)
    var_a = cfg.h2 * cfg.var_total
    var_e = (1 - cfg.h2) * cfg.var_total
    n_criaderos = 25

    filas: list[dict] = []
    contador = 0

    # Fundadores: sin padres conocidos, valor genético ~ N(0, var_a)
    for sexo, n in (("M", cfg.n_fundadores_machos), ("F", cfg.n_fundadoras_hembras)):
        for _ in range(n):
            filas.append(
                dict(
                    id=_id(contador), sexo=sexo, anio_nac=cfg.anio_inicio - int(rng.integers(4, 15)),
                    padre_id=None, madre_id=None,
                    criadero=int(rng.integers(n_criaderos)),
                    a_verdadero=rng.normal(0, np.sqrt(var_a)),
                )
            )
            contador += 1

    df = pd.DataFrame(filas)
    for g in range(cfg.n_generaciones):
        anio = cfg.anio_inicio + g
        # Generaciones solapadas: reproductores de 4 a 16 años
        disp = df[(df.anio_nac <= anio - 4) & (df.anio_nac >= anio - 16)]
        machos, hembras = disp[disp.sexo == "M"], disp[disp.sexo == "F"]
        # Los sementales exitosos se usan más (selección por valor genético + azar)
        w = np.exp(machos.a_verdadero.values / np.sqrt(var_a))
        w = w / w.sum()
        nuevos = []
        for _ in range(cfg.crias_por_generacion):
            p = machos.iloc[rng.choice(len(machos), p=w)]
            m = hembras.iloc[rng.integers(len(hembras))]
            mendel = rng.normal(0, np.sqrt(var_a / 2))
            nuevos.append(
                dict(
                    id=_id(contador), sexo=str(rng.choice(["M", "F"])),
                    anio_nac=anio,
                    padre_id=p.id, madre_id=m.id,
                    criadero=int(m.criadero),  # la cría nace en el criadero de la madre
                    a_verdadero=(p.a_verdadero + m.a_verdadero) / 2 + mendel,
                )
            )
            contador += 1
        df = pd.concat([df, pd.DataFrame(nuevos)], ignore_index=True)

    # Eventos: varios por año, con nivel
    eventos = []
    eid = 0
    anio_max = int(df.anio_nac.max()) + 6
    for anio in range(cfg.anio_inicio + 2, anio_max + 1):
        for _ in range(12):
            eventos.append(
                dict(
                    evento_id=f"E{eid:05d}",
                    fecha=pd.Timestamp(anio, int(rng.integers(1, 13)), int(rng.integers(1, 28))),
                    nivel=str(rng.choice(["local", "nacional", "internacional"], p=[0.5, 0.35, 0.15])),
                    modalidad=cfg.modalidad,
                )
            )
            eid += 1
    ev = pd.DataFrame(eventos)
    efecto_nivel = {"local": 0.0, "nacional": -0.15, "internacional": -0.3}

    # Resultados: solo compiten los nacidos (descendencia), no los fundadores
    compiten = df[(df.padre_id.notna()) & (rng.random(len(df)) < cfg.prop_compite)]
    res = []
    for _, h in compiten.iterrows():
        n = int(rng.integers(cfg.competencias_por_caballo[0], cfg.competencias_por_caballo[1] + 1))
        for _ in range(n):
            elegibles = ev[(ev.fecha.dt.year - h.anio_nac >= 3) & (ev.fecha.dt.year - h.anio_nac <= 12)]
            if elegibles.empty:
                break
            e = elegibles.iloc[rng.integers(len(elegibles))]
            edad = e.fecha.year - h.anio_nac
            ef_edad = -0.02 * (edad - 6) ** 2 / 4  # pico a los ~6 años
            puntaje = (
                8.0 + h.a_verdadero + ef_edad + efecto_nivel[e.nivel]
                + rng.normal(0, np.sqrt(var_e))
            )
            res.append(dict(caballo_id=h.id, evento_id=e.evento_id, edad=int(edad), puntaje=puntaje))
    r = pd.DataFrame(res)
    # Puesto dentro del evento
    r["n_competidores"] = r.groupby("evento_id").caballo_id.transform("count")
    r["puesto"] = r.groupby("evento_id").puntaje.rank(ascending=False, method="first").astype(int)

    caballos = df.copy()
    return caballos, ev, r
