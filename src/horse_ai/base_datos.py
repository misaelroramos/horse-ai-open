"""Base local DuckDB del criadero, reconstruida desde los CSV.

Los CSV son la fuente de verdad; el archivo .duckdb es un derivado que se puede borrar y volver a crear:

- data/processed/pedigri.csv, cruces_candidatos.csv, cruces_realizados.csv  (de scripts/cargar_datos_reales.py)
- data/raw/**/pedigri_sementales_web_*.csv                                (sementales verificados en la web)
- data/raw/**/pedigri_andares_*.csv                                         (padre y madre leídos en la app Andares)
- data/processed/pedigri_ferias.csv                                         (pedigrí de ganadores de ferias, si existe)
- data/raw/ferias/ferias.csv, resultados_ferias.csv                           (ferias y sus resultados, si existen)
- data/raw/**/fedequinas_ranking_<andar>_<AAAA-MM-DD>.csv                    (ranking anual, si existe)

La base se arma en un archivo temporal y solo al final reemplaza a la anterior, así que un error no deja
una base a medias.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import duckdb
import pandas as pd

from horse_ai.ingesta import normalizar_nombre

ESQUEMA = Path(__file__).with_name("esquema_criadero.sql")

COLUMNAS_FERIAS = ["feria_id", "nombre", "ciudad", "departamento", "fecha_inicio", "fecha_fin", "grado",
                   "temporada", "fuente"]
COLUMNAS_RESULTADOS = ["feria_id", "ejemplar", "andar", "categoria", "puesto", "premio", "puntos", "criadero",
                       "propietario", "jinete", "juez", "fuente", "observaciones"]
ANDAR_ARCHIVO = {"p3": "P3", "trocha": "P3", "p1": "P1", "paso_fino": "P1", "p2": "P2", "trote_galope": "P2"}
TIPO_CRUCE ={"Nacimientos": "nacimiento", "Embriones": "embrion"}


class BaseEnUso(RuntimeError):
    pass


def _alias(raw: Path) -> dict[str, str]:
    ruta = raw / "alias_nombres.csv"
    if not ruta.exists():
        return {}
    t = pd.read_csv(ruta, comment="#")
    alias = {normalizar_nombre(a): normalizar_nombre(n) for a, n in zip(t.alias, t.nombre)}
    # Encadena: si A -> B y B -> C, entonces A -> C (sin quedarse en ciclos).
    for a in alias:
        vistos = {a}
        while alias[a] in alias and alias[a] not in vistos:
            vistos.add(alias[a])
            alias[a] = alias[alias[a]]
    return alias


def _aplicar_alias(t: pd.DataFrame, alias: dict[str, str]) -> pd.DataFrame:
    """Aplica los alias a id, padre_id y madre_id y junta las filas que quedan con el mismo id."""
    t = t.copy()
    for c in ("id", "padre_id", "madre_id"):
        if c in t:
            t[c] = t[c].map(lambda x: alias.get(x, x) if isinstance(x, str) else x)
    return t.groupby("id", sort=False).first().reset_index()


def _fechas(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, errors="coerce").dt.date


def _insertar(con, tabla: str, df: pd.DataFrame) -> None:
    if df.empty:
        return
    con.register("_df", df)
    cols = ", ".join(df.columns)
    con.execute(f"INSERT INTO {tabla} ({cols}) SELECT {cols} FROM _df")
    con.unregister("_df")


class _Resolver:
    """Convierte un nombre escrito de cualquier forma en el id de ejemplares (o None si no está)."""

    def __init__(self, ejemplares: pd.DataFrame, alias: dict[str, str]):
        self.ids = set(ejemplares.id)
        self.por_nombre = dict(zip(ejemplares.nombre, ejemplares.id))
        self.alias = alias

    def __call__(self, nombre) -> str | None:
        if nombre is None or pd.isna(nombre):
            return None
        if nombre in self.por_nombre:
            return self.por_nombre[nombre]
        k = normalizar_nombre(nombre)
        k = self.alias.get(k, k)
        if k in self.ids:
            return k
        sin_fc = re.sub(r" FC$", "", k)          # "SILUETA DE RANCHO ALEGRE FC" = "... (FC)"
        return sin_fc if sin_fc in self.ids else None


def _pedigri_web(raw: Path, alias: dict[str, str]) -> pd.DataFrame:
    """data/raw/**/pedigri_sementales_web_*.csv (ejemplar, padre, madre, abuelo_materno) -> filas de pedigrí.

    El abuelo materno se guarda como padre de la madre.
    """
    def clave(x):
        if x is None or pd.isna(x) or not str(x).strip():
            return None
        k = normalizar_nombre(x)
        return alias.get(k, k)

    filas = []
    for f in sorted(raw.glob("**/pedigri_sementales_web_*.csv")):
        for _, r in pd.read_csv(f).iterrows():
            e, pa, ma, ab = (clave(r.get(c)) for c in ("ejemplar", "padre", "madre", "abuelo_materno"))
            if e is None:
                continue
            filas.append(dict(id=e, nombre=r.ejemplar, padre_id=pa, madre_id=ma))
            if pa:
                filas.append(dict(id=pa, nombre=r.padre, sexo="M"))
            if ma:
                filas.append(dict(id=ma, nombre=r.madre, sexo="F", padre_id=ab))
            if ab:
                filas.append(dict(id=ab, nombre=r.abuelo_materno, sexo="M"))
    if not filas:
        return pd.DataFrame(columns=["id"])
    t = pd.DataFrame(filas)
    # Varias filas del mismo caballo: se juntan tomando el primer dato no vacío de cada columna.
    return t.groupby("id", sort=False).first().reset_index()


def _pedigri_andares(raw: Path, alias: dict[str, str]) -> pd.DataFrame:
    """data/raw/**/pedigri_andares_*.csv (ejemplar, padre, madre) -> filas de pedigrí leídas en la app Andares."""
    def clave(x):
        if x is None or pd.isna(x) or not str(x).strip():
            return None
        k = normalizar_nombre(x)
        return alias.get(k, k)

    filas = []
    for f in sorted(raw.glob("**/pedigri_andares_*.csv")):
        for _, r in pd.read_csv(f).iterrows():
            e, pa, ma = (clave(r.get(c)) for c in ("ejemplar", "padre", "madre"))
            if e is None:
                continue
            filas.append(dict(id=e, nombre=r.ejemplar, padre_id=pa, madre_id=ma))
    if not filas:
        return pd.DataFrame(columns=["id", "padre_id", "madre_id"])
    return pd.DataFrame(filas).groupby("id", sort=False).first().reset_index()


def _pedigri_combinado(processed: Path, raw: Path, alias: dict[str, str]) -> tuple[pd.DataFrame, list[str]]:
    """Junta las fuentes de pedigrí en orden de prioridad:

    1. data/processed/pedigri.csv (Excel del criadero + Fedequinas, armado por cargar_datos_reales.py)
    2. data/raw/**/pedigri_sementales_web_*.csv (sementales verificados en la web)
    3. data/processed/pedigri_ferias.csv (ganadores de ferias)

    Al final, data/raw/**/pedigri_andares_*.csv (app Andares) pasa por encima de las tres: es el registro.

    Cada fuente agrega caballos nuevos y llena padres o madres que faltan. Si dos fuentes dan un padre o madre
    distinto para el mismo caballo, se conserva el de la fuente con prioridad y se reporta como conflicto.
    """
    p = _aplicar_alias(pd.read_csv(processed / "pedigri.csv"), alias)
    fuentes = [("web", _pedigri_web(raw, alias))]
    if (processed / "pedigri_ferias.csv").exists():
        fuentes.append(("ferias", _aplicar_alias(pd.read_csv(processed / "pedigri_ferias.csv"), alias)))
    conflictos = []
    for nombre, f in fuentes:
        if f.empty:
            continue
        comunes = p.merge(f, on="id", suffixes=("", "_f"))
        for c in ("padre_id", "madre_id"):
            if c in comunes and c + "_f" in comunes:
                d = comunes[comunes[c].notna() & comunes[c + "_f"].notna() & (comunes[c] != comunes[c + "_f"])]
                conflictos += [f"{i}: {c} {a} (se dejó) vs {b} ({nombre})"
                               for i, a, b in zip(d.id, d[c], d[c + "_f"])]
        p = p.set_index("id").combine_first(f.set_index("id")).reset_index()
    # Andares (registro de la asociación) va por encima de todo: si da otro padre o madre, se cambia.
    a = _pedigri_andares(raw, alias)
    if not a.empty:
        comunes = p.merge(a, on="id", suffixes=("", "_a"))
        for c in ("padre_id", "madre_id"):
            d = comunes[comunes[c].notna() & comunes[c + "_a"].notna() & (comunes[c] != comunes[c + "_a"])]
            conflictos += [f"{i}: {c} {x} -> {y} (se cambió por Andares)" for i, x, y in zip(d.id, d[c], d[c + "_a"])]
        # Solo cambian padre y madre; el nombre y los demás datos de la fuente original se conservan.
        p = p.set_index("id")
        a = a.set_index("id")
        p = p.combine_first(a)
        p.update(a[["padre_id", "madre_id"]])
        p = p.reset_index()
    return p, conflictos


def _ejemplares(processed: Path, raw: Path, alias: dict[str, str]) -> tuple[pd.DataFrame, list[str]]:
    p, conflictos = _pedigri_combinado(processed, raw, alias)
    for c in ("padre_id", "madre_id", "registro", "andar", "criadero", "fecha_nacimiento", "hoja", "puntos",
              "hijos", "completitud_2gen"):
        if c not in p:
            p[c] = None
    # Padres que no tienen fila propia: se agregan con lo único que se sabe (su nombre y sexo).
    faltan = []
    for col, sexo in (("padre_id", "M"), ("madre_id", "F")):
        for i in set(p[col].dropna()) - set(p.id):
            faltan.append(dict(id=i, nombre=i, sexo=sexo))
    if faltan:
        p = pd.concat([p, pd.DataFrame(faltan)], ignore_index=True)
    p["fecha_nacimiento"] = _fechas(p.fecha_nacimiento)
    p["puntos"] = pd.to_numeric(p.puntos, errors="coerce")
    p["completitud_2gen"] = pd.to_numeric(p.completitud_2gen, errors="coerce")
    p["hijos"] = pd.to_numeric(p.hijos, errors="coerce").round().astype("Int64")
    p = p.rename(columns={"hoja": "hoja_origen"})
    p["sexo"] = p.sexo.where(p.sexo.isin(["M", "F"]))
    return p, conflictos


def _cruces(processed: Path, resolver: _Resolver, ejemplares: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    sin_id, partes = [], []
    andar = dict(zip(ejemplares.id, ejemplares.get("andar")))

    cand = processed / "cruces_candidatos.csv"
    if cand.exists():
        c = pd.read_csv(cand)
        partes.append(pd.DataFrame(dict(tipo="candidato", padre=c.semental, madre=c.yegua, fecha=None,
                                        sexo_cria=None, andar_madre=c.get("andar_yegua"),
                                        endogamia_minima=c.endogamia_minima, evidencia=c.evidencia)))
    real = processed / "cruces_realizados.csv"
    if real.exists():
        r = pd.read_csv(real)
        partes.append(pd.DataFrame(dict(tipo=r.tipo.map(TIPO_CRUCE).fillna(r.tipo.str.lower()), padre=r.padre,
                                        madre=r.madre, fecha=r.fecha, sexo_cria=r.get("sexo_cria"),
                                        andar_madre=None, endogamia_minima=r.endogamia_minima,
                                        evidencia=r.evidencia)))
    if not partes:
        return pd.DataFrame(), sin_id
    t = pd.concat(partes, ignore_index=True)
    t["padre_id"], t["madre_id"] = t.padre.map(resolver), t.madre.map(resolver)
    malos = t.padre_id.isna() | t.madre_id.isna()
    sin_id = sorted({f"{a} x {b}" for a, b in zip(t.padre[malos], t.madre[malos])})
    t = t[~malos].copy()
    t["andar_madre"] = t.andar_madre.fillna(t.madre_id.map(andar))
    t["fecha"] = _fechas(t.fecha)
    return t.drop(columns=["padre", "madre"]), sin_id


def _ferias(raw: Path, resolver: _Resolver) -> tuple[pd.DataFrame, pd.DataFrame, list[str], int]:
    dir_ferias = raw / "ferias"
    f_csv, r_csv = dir_ferias / "ferias.csv", dir_ferias / "resultados_ferias.csv"
    ferias = pd.read_csv(f_csv) if f_csv.exists() else pd.DataFrame(columns=COLUMNAS_FERIAS)
    res = pd.read_csv(r_csv) if r_csv.exists() else pd.DataFrame(columns=COLUMNAS_RESULTADOS)
    ferias = ferias[[c for c in COLUMNAS_FERIAS if c in ferias.columns]].copy()
    for c in ("fecha_inicio", "fecha_fin"):
        if c in ferias:
            ferias[c] = _fechas(ferias[c])
    if "temporada" not in ferias and "fecha_inicio" in ferias:
        ferias["temporada"] = pd.to_datetime(ferias.fecha_inicio).dt.year
    if not ferias.empty and "temporada" in ferias:
        ferias["temporada"] = pd.to_numeric(ferias.temporada, errors="coerce").astype("Int64")

    res = res[[c for c in COLUMNAS_RESULTADOS if c in res.columns]].rename(columns={"ejemplar": "ejemplar_nombre"})
    vacio = res.ejemplar_nombre.isna() | (res.ejemplar_nombre.astype(str).str.strip() == "")
    sin_nombre = int(vacio.sum())      # premios sin nombre de caballo: no se pueden usar, se omiten y se avisa
    res = res[~vacio].copy()
    res["ejemplar_id"] = res.ejemplar_nombre.map(resolver) if not res.empty else None
    if "puesto" in res:
        res["puesto"] = pd.to_numeric(res.puesto, errors="coerce").astype("Int64")
    sin_feria = sorted(set(res.feria_id) - set(ferias.feria_id)) if not res.empty else []
    if sin_feria:
        raise ValueError(f"resultados_ferias.csv usa ferias que no están en ferias.csv: {sin_feria}")
    sin_reconocer = sorted(set(res.ejemplar_nombre[res.ejemplar_id.isna()])) if not res.empty else []
    return ferias, res, sin_reconocer, sin_nombre


def _ranking(raw: Path, resolver: _Resolver) -> pd.DataFrame:
    partes = []
    for f in sorted(raw.glob("**/fedequinas_ranking_*.csv")):
        m = re.search(r"fedequinas_ranking_(.+)_(\d{4}-\d{2}-\d{2})\.csv$", f.name)
        if not m:
            continue
        t = pd.read_csv(f).rename(columns={"ejemplar": "ejemplar_nombre"})
        andar = m.group(1).lower()
        t["andar"] = ANDAR_ARCHIVO.get(andar, andar)
        t["fecha_corte"] = pd.Timestamp(m.group(2)).date()
        partes.append(t)
    if not partes:
        return pd.DataFrame()
    t = pd.concat(partes, ignore_index=True)
    t["ejemplar_id"] = t.ejemplar_nombre.map(resolver)
    return t[["fecha_corte", "andar", "categoria", "puesto", "ejemplar_nombre", "ejemplar_id", "puntos"]]


def construir_base(data: Path, destino: Path) -> dict:
    """Crea (o reemplaza) la base en `destino` con todo lo que hay en `data`. Devuelve un resumen."""
    data, destino = Path(data), Path(destino)
    processed, raw = data / "processed", data / "raw"
    if destino.exists():
        try:
            duckdb.connect(str(destino)).close()
        except duckdb.IOException as e:
            raise BaseEnUso(f"La base {destino} está abierta en otro programa (¿duckdb -ui?). Ciérrelo y repita.") from e

    alias = _alias(raw)
    ejemplares, conflictos = _ejemplares(processed, raw, alias)
    resolver = _Resolver(ejemplares, alias)
    cruces, cruces_sin_id = _cruces(processed, resolver, ejemplares)
    ferias, resultados, sin_reconocer, sin_nombre = _ferias(raw, resolver)
    ranking = _ranking(raw, resolver)

    tmp = destino.with_suffix(".tmp.duckdb")
    tmp.unlink(missing_ok=True)
    con = duckdb.connect(str(tmp))
    try:
        con.execute(ESQUEMA.read_text(encoding="utf-8"))
        cols_e = ["id", "nombre", "sexo", "registro", "andar", "criadero", "fecha_nacimiento", "hoja_origen",
                  "puntos", "hijos", "completitud_2gen"]
        _insertar(con, "ejemplares", ejemplares[[c for c in cols_e if c in ejemplares.columns]])
        _insertar(con, "pedigri", ejemplares[["id", "padre_id", "madre_id"]])
        _insertar(con, "cruces", cruces)
        _insertar(con, "ferias", ferias)
        _insertar(con, "resultados_ferias", resultados)
        _insertar(con, "ranking_fedequinas", ranking)
        tablas = ["ejemplares", "pedigri", "cruces", "ferias", "resultados_ferias", "ranking_fedequinas"]
        conteo = {t: con.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in tablas}
        con.execute("CHECKPOINT")
    finally:
        con.close()
    os.replace(tmp, destino)
    return dict(filas=conteo, cruces_sin_id=cruces_sin_id, resultados_sin_reconocer=sin_reconocer,
                resultados_sin_nombre=sin_nombre, conflictos_pedigri=conflictos)
