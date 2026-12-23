"""Calculadora de cruces: dada una yegua, ordena sementales candidatos por desempeño esperado de la cría."""
from __future__ import annotations

import pandas as pd

from .features import fila_features
from .modelo import ModeloCruces


def nivel_evidencia(n_hijos: int) -> str:
    """Cuántos hijos con resultados respaldan al semental. Con poca evidencia el orden NO es confiable."""
    return "baja" if n_hijos < 3 else "media" if n_hijos < 10 else "alta"


def evaluar_cruce(modelo: ModeloCruces, ix, padre: str, madre: str, anio: int) -> pd.Series:
    X = pd.DataFrame([fila_features(ix, padre, madre, anio)])
    return modelo.predecir(X).iloc[0]


def ranking_sementales(modelo: ModeloCruces, ix, madre: str, candidatos: list[str], anio: int) -> pd.DataFrame:
    """Ordena `candidatos` por mediana esperada. Incluye el intervalo calibrado y la evidencia disponible."""
    filas = []
    for p in candidatos:
        f = fila_features(ix, p, madre, anio)
        filas.append(dict(semental=p, **f))
    X = pd.DataFrame(filas).set_index("semental")
    out = modelo.predecir(X)
    out["hijos_evaluados_padre"] = X["padre_prog_n"].astype(int)
    out["endogamia"] = X["endogamia"].round(4)
    out["evidencia"] = out["hijos_evaluados_padre"].map(nivel_evidencia)
    return out.sort_values("mediana", ascending=False).round(3)
