"""Coeficiente de endogamia de un cruce (yegua x semental), método tabular exacto.

F(cría) = 1/2 * a(semental, yegua),  con a = parentesco aditivo calculado por recursión:
    a(x, x) = 1 + F(x),   a(x, y) = 1/2 * ( a(x, padre_y) + a(x, madre_y) )   (y es el más joven)
Esto equivale a la fórmula de caminos de Wright pero sin contar caminos que pasan dos veces por el mismo
caballo (error de la versión anterior) y sin aproximar F de los ancestros.

Solo se consideran ancestros hasta `max_gen` generaciones (6 por defecto, como la genealogía de Andares);
un ancestro más lejano se trata como desconocido. Con pedigríes cortos el resultado es un MÍNIMO.
"""
from __future__ import annotations

import pandas as pd


def _conocido(x) -> bool:
    return x is not None and not (isinstance(x, float) and pd.isna(x))


def _subpedigri(c: pd.DataFrame, raices: list[str], max_gen: int) -> dict[str, tuple[str | None, str | None]]:
    """{caballo: (padre, madre)} para los ancestros de `raices` hasta max_gen generaciones."""
    out: dict[str, tuple[str | None, str | None]] = {}
    frontera = [(r, 0) for r in raices]
    while frontera:
        x, g = frontera.pop()
        if x in out:
            continue
        if x in c.index and g < max_gen:
            s, d = c.at[x, "padre_id"], c.at[x, "madre_id"]
            s, d = (s if _conocido(s) else None), (d if _conocido(d) else None)
        else:
            s = d = None
        out[x] = (s, d)
        for p in (s, d):
            if p is not None:
                frontera.append((p, g + 1))
    return out


def coef_endogamia(c: pd.DataFrame, padre: str, madre: str, max_gen: int = 6) -> float:
    """`c` indexado por id con columnas padre_id y madre_id."""
    ped = _subpedigri(c, [padre, madre], max_gen)
    rank: dict[str, int] = {}
    en_curso: set[str] = set()

    def rk(x: str) -> int:
        if x in rank:
            return rank[x]
        if x in en_curso:
            raise ValueError(f"Ciclo en el pedigrí en torno a {x}")
        en_curso.add(x)
        s, d = ped[x]
        rank[x] = 0 if s is None and d is None else 1 + max(rk(p) for p in (s, d) if p is not None)
        en_curso.discard(x)
        return rank[x]

    memo: dict[tuple[str, str], float] = {}

    def f(x: str) -> float:
        s, d = ped[x]
        return 0.5 * a(s, d) if s is not None and d is not None else 0.0

    def a(x: str | None, y: str | None) -> float:
        if x is None or y is None:
            return 0.0
        if rk(x) < rk(y):
            x, y = y, x                     # x = el más joven (mayor rango)
        if x == y:
            return 1.0 + f(x)
        k = (x, y)
        if k not in memo:
            s, d = ped[x]
            memo[k] = 0.0 if s is None and d is None else 0.5 * (a(s, y) + a(d, y))
        return memo[k]

    return 0.5 * a(padre, madre)
