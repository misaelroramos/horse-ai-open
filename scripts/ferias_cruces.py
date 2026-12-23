"""Cruces ganadores en ferias 2025-2026 y su relación con los reproductores del criadero.

Entrada (data/, ignorado por git):
  data/raw/ferias/instagram_fedequinas_posts.json   [{"url":..., "texto":...}] posts de resultados
  data/raw/santa_isabel.xlsx                        base del criadero (hojas Yeguas, Caballos, Ventas, ...)
  data/raw/ferias/fedequinas_reproductores_trocha_2026-12-04.csv (opcional, ranking oficial)
  data/raw/ferias/andares_premios_trocha.csv        (opcional) premios transcritos de la app Andares

Salida en data/raw/ferias/ (formato que carga scripts/crear_base_datos.py en la base DuckDB):
  ferias.csv, resultados_ferias.csv (padre/madre/abuelo materno en observaciones)
  cruces_ferias.csv            padre, madre y abuelo materno de cada ejemplar premiado

Salida en data/processed/:
  ferias_resultados.csv        un renglón por ejemplar premiado con padre, madre y abuelo materno
  cruces_ganadores.csv         padre x madre
  padres_ganadores.csv         por modalidad
  nicks_padre_x_abuelo.csv     padre x abuelo materno (afinidad de líneas)
  criadero_en_ferias.csv       premios donde aparece un caballo de la base del criadero
  reproductores_criadero.csv   cuántos hijos premiados tiene cada padre/madre usado en el criadero
  pedigri_ferias.csv           pedigrí (ejemplar -> padre, madre; madre -> abuelo materno) para endogamia/BLUP

Los puntos son una escala indicativa propia (GC=10, GCR=8, ...), no el puntaje oficial.
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

from horse_ai.ferias import a_cruces, a_formato_base, cargar_andares, parsear_posts, resumen_cruces, unir_andares
from horse_ai.ingesta import Pedigri, normalizar_nombre

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)
CRIADERO = "SANTA ISABEL"
DESDE = pd.Timestamp("2025-01-01")

posts = json.loads((RAW / "ferias" / "instagram_fedequinas_posts.json").read_text())
# Cuentas de asociaciones (formato ficha): instagram_<cuenta>_posts.json con url, fecha (ISO) y texto.
# Sus posts no nombran la feria, así que el evento queda como cuenta + mes de publicación.
for f in sorted((RAW / "ferias").glob("instagram_*_posts.json")):
    cuenta = f.stem.removeprefix("instagram_").removesuffix("_posts")
    if cuenta == "fedequinas":
        continue
    for p in json.loads(f.read_text()):
        p.setdefault("evento", f"Publicaciones @{cuenta} {str(p.get('fecha', ''))[:7]}")
        posts.append(p)
# Una misma feria aparece escrita de varias formas en los posts (typos, "49"/"9", con o sin sede).
# Se unifican a un nombre por feria; el orden importa (primera regla que coincide).
FERIAS_CANONICAS = [
    (r"41 EXPO NACIONAL EQUINA", "41 EXPO NACIONAL EQUINA GIRARDOT 2025"),
    (r"EXPO ORIENTE.*2025|^(49|9) EXPO ORIENTE", "49 EXPO ORIENTE ASDESILLA GRADO A 2025"),
    (r"50 EXPO ORIENTE|EXPO ORIENTE.*2026", "50 EXPO ORIENTE ASDESILLA GRADO A 2026"),
    (r"EXPOSEDE 2025", "35 EXPOSEDE ASDESILLA RIONEGRO GRADO B 2025"),
    (r"EXPOSEDE 2026", "36 EXPOSEDE ASDESILLA RIONEGRO GRADO B 2026"),
    (r"\bII EXPOFUTURO", "II EXPOFUTURO ASDESILLA RIONEGRO 2025"),
    (r"\b3 EXPOFUTURO", "III EXPOFUTURO ASDESILLA RIONEGRO 2026"),
    (r"X?XIII EXPO RIONEGRO 2025", "XXIII EXPO RIONEGRO GRADO B 2025"),
    (r"EXPORIONEGRO 2026", "XXIV EXPO RIONEGRO GRADO B 2026"),
    (r"66 (EXPOINTERNACIONAL|FERIA DE LAS FLORES)", "66 EXPOINTERNACIONAL FERIA DE LAS FLORES ASDESILLA RIONEGRO GRADO AA 2025"),
    (r"67 (EXPOINTERNACIONAL|FERIA DE LAS FLORES)", "67 EXPOINTERNACIONAL FERIA DE LAS FLORES ASDESILLA RIONEGRO GRADO AA 2026"),
]


def feria_canonica(evento: str) -> str:
    for patron, nombre in FERIAS_CANONICAS:
        if re.search(patron, evento or "", re.I):
            return nombre
    return evento


df = parsear_posts(posts)
df["evento"] = df["evento"].map(feria_canonica)

# Posts sin encabezado ("Viernes 21 de febrero / CAMPEONA JOVEN ..."): se asignan a la única feria
# que se estaba publicando esos días (rango de fechas de sus otros posts, ±1 día).
_rangos = (df[df.evento.str.strip().astype(bool)].groupby("evento").fecha_post.agg(["min", "max"]))
_un_dia = pd.Timedelta(days=1)


def _feria_por_fecha(fecha):
    if pd.isna(fecha):
        return ""
    hit = _rangos[(_rangos["min"] - _un_dia <= fecha) & (fecha <= _rangos["max"] + _un_dia)]
    return hit.index[0] if len(hit) == 1 else ""


_sin = ~df.evento.fillna("").str.strip().astype(bool)
df.loc[_sin, "evento"] = df.loc[_sin, "fecha_post"].map(_feria_por_fecha)
print(f"Posts sin feria en el texto: {_sin.sum()} premios, asignados por fecha: "
      f"{df.loc[_sin, 'evento'].astype(bool).sum()}")
df = df.drop_duplicates(subset=["evento", "subevento", "modalidad", "categoria", "titulo", "ejemplar_id"])
df = df[df.fecha_post.isna() | (df.fecha_post >= DESDE)]
_andares = RAW / "ferias" / "andares_premios_trocha.csv"
if _andares.exists():
    da = cargar_andares(_andares)
    da["evento"] = da["evento"].map(feria_canonica)
    antes = len(df)
    df = unir_andares(df, da)
    print(f"Andares: {len(da)} premios en {da.evento.nunique()} ferias "
          f"(se reemplazaron {antes + len(da) - len(df)} premios de posts de esas mismas ferias)")
df.to_csv(OUT / "ferias_resultados.csv", index=False)
ferias, resultados = a_formato_base(df)
ferias.to_csv(RAW / "ferias" / "ferias.csv", index=False)
resultados.to_csv(RAW / "ferias" / "resultados_ferias.csv", index=False)
a_cruces(df).to_csv(RAW / "ferias" / "cruces_ferias.csv", index=False)
print(f"{len(posts)} posts -> {len(df)} premios con cruce, {df.ejemplar_id.nunique()} ejemplares, "
      f"{df.evento.nunique()} eventos")
print(df.modalidad.value_counts(dropna=False).to_string(), "\n")

resumen_cruces(df, ("modalidad", "padre_id", "madre_id")).to_csv(OUT / "cruces_ganadores.csv", index=False)
padres = resumen_cruces(df, ("modalidad", "padre_id"))
padres.to_csv(OUT / "padres_ganadores.csv", index=False)
resumen_cruces(df.dropna(subset=["abuelo_materno_id"]), ("modalidad", "padre_id", "abuelo_materno_id")).to_csv(
    OUT / "nicks_padre_x_abuelo.csv", index=False)

# ---- Base del criadero -------------------------------------------------------------------------------------
xlsx = RAW / "santa_isabel.xlsx"
if not xlsx.exists():
    sys.exit(f"Falta {xlsx}; se generaron solo las tablas generales.")
base = []
for hoja in ("Yeguas", "Caballos", "Ventas", "Nacimientos", "Embriones"):
    try:
        t = pd.read_excel(xlsx, sheet_name=hoja, header=1)
    except ValueError:
        continue
    for col in ("Nombre", "Madre", "Padre"):
        if col in t:
            base += [(n, hoja, col) for n in t[col].dropna().astype(str) if n.strip()]
base = pd.DataFrame(base, columns=["nombre", "hoja", "rol"]).assign(id=lambda d: d.nombre.map(normalizar_nombre))
ids_base = set(base.id)

# La base usa nombres cortos ("Dorado", "Lucero"); se emparejan con el nombre completo SOLO como sugerencia.
todos = pd.unique(df[["ejemplar_id", "padre_id", "madre_id", "abuelo_materno_id"]].values.ravel())
todos = [x for x in todos if isinstance(x, str)]


def candidatos(corto: str) -> list[str]:
    if corto in todos:
        return [corto]
    return [x for x in todos if x.startswith(corto + " ")]


filas = []
for corto in sorted(ids_base):
    for completo in candidatos(corto):
        for rol, col in (("padre", "padre_id"), ("madre", "madre_id"), ("abuelo_materno", "abuelo_materno_id"),
                         ("ejemplar", "ejemplar_id")):
            sub = df[df[col] == completo]
            if len(sub):
                filas.append(dict(nombre_base=corto, nombre_en_ferias=completo, exacto=corto == completo, rol=rol,
                                  ejemplares_premiados=sub.ejemplar_id.nunique(), premios=len(sub),
                                  gran_campeonatos=int((sub.titulo == "GC").sum()),
                                  puntos_indicativos=sub.puntos_indicativos.sum(),
                                  modalidades=", ".join(sorted(sub.modalidad.dropna().unique())),
                                  ejemplos="; ".join(sorted(set(sub.ejemplar)))[:250]))
rep = pd.DataFrame(filas)
if len(rep):
    rep = rep.sort_values(["rol", "puntos_indicativos"], ascending=[True, False])
rep.to_csv(OUT / "reproductores_criadero.csv", index=False)

mask = pd.Series(False, index=df.index)
for col in ("ejemplar_id", "padre_id", "madre_id", "abuelo_materno_id"):
    mask |= df[col].fillna("").str.contains(CRIADERO)
crio = df[mask]
crio.to_csv(OUT / "criadero_en_ferias.csv", index=False)

# ---- Pedigrí ---------------------------------------------------------------------------------------------
p = Pedigri()
ofi = RAW / "ferias" / "fedequinas_reproductores_trocha_2026-12-04.csv"
if ofi.exists():
    for _, r in pd.read_csv(ofi).iterrows():
        p.agregar(r.ejemplar, r.sexo, padre=r.padre, madre=r.madre, registro=r.registro)
for _, r in df.iterrows():
    p.agregar(r.ejemplar, padre=r.padre, madre=r.madre)
    if isinstance(r.abuelo_materno, str) and r.abuelo_materno:
        p.agregar(r.madre, "F", padre=r.abuelo_materno)
p.a_tabla().to_csv(OUT / "pedigri_ferias.csv", index=False)

pd.set_option("display.width", 200)
print("Pedigrí:", p.resumen(), f"conflictos de padres entre fuentes: {len(p.conflictos)}\n")
print("Top padres en trocha (ejemplares distintos premiados):")
print(padres[padres.modalidad == "trocha"].head(15)[["padre_id", "ejemplares_distintos", "premios", "gran_campeonatos",
                                                     "puntos_indicativos"]].to_string(index=False))
print(f"\nPremios con caballos 'de {CRIADERO}' en el cruce: {len(crio)}")
if len(rep):
    print("\nReproductores de la base con hijos premiados:")
    print(rep[rep.rol.isin(["padre", "madre"])][["nombre_base", "nombre_en_ferias", "exacto", "rol",
                                                  "ejemplares_premiados", "gran_campeonatos"]].to_string(index=False))
