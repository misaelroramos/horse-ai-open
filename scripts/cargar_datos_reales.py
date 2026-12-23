"""Arma el pedigrí con lo que hay hoy (Fedequinas + datos del criadero + sementales candidatos)
y calcula la endogamia de cada cruce posible. Solo usa data/ (ignorado por git).

Fuentes en data/raw:
- fedequinas_reproductores_p3_*.csv     reproductores P3 con padre y madre
- santa_isabel.xlsx                     Excel del criadero (hojas Yeguas, Caballos, Ventas, Nacimientos, Embriones).
                                        Si no está, se usa yeguas_criadero_santa_isabel.csv (columna padre opcional).
- sementales_candidatos.csv             candidatos (columnas padre y madre opcionales)
- alias_nombres.csv                     nombres cortos del criador -> nombre completo (revisión humana)

Salidas en data/processed:
- pedigri.csv                 un caballo por fila, con padre_id, madre_id y completitud del pedigrí
- cruces_candidatos.csv       todo semental candidato x yegua: endogamia mínima, evidencia y andar de la yegua
- cruces_realizados.csv       nacimientos y embriones del criadero con su endogamia

IMPORTANTE: el pedigrí actual es corto, así que la endogamia calculada es un MÍNIMO. Con evidencia "baja",
un 0 significa "no se sabe", no "sin parentesco".
"""
from pathlib import Path

import pandas as pd

from horse_ai.endogamia import coef_endogamia
from horse_ai.ingesta import Pedigri, cargar_alias, leer_excel_criadero

DATA = Path(__file__).resolve().parents[1] / "data"
RAW, OUT = DATA / "raw", DATA / "processed"
EXCEL = RAW / "santa_isabel.xlsx"
SEXO_HOJA = {"Yeguas": "F", "Caballos": "M", "Ventas": None}


def _col(r, nombre):
    return r[nombre] if nombre in r.index else None


def _fecha(x):
    return None if x is None or pd.isna(x) else pd.Timestamp(x).date().isoformat()


alias_csv = RAW / "alias_nombres.csv"
p = Pedigri(cargar_alias(alias_csv) if alias_csv.exists() else None)

# 1) Reproductores y reproductoras P3 de Fedequinas (padre y madre, un nivel)
for f in sorted(RAW.glob("fedequinas_reproductores_p3_*.csv")):
    for _, r in pd.read_csv(f).iterrows():
        p.agregar(r.ejemplar, r.sexo, padre=r.padre, madre=r.madre, registro=r.registro, puntos=r.puntos, hijos=r.hijos)

# 2) Criadero: Excel completo si está; si no, el CSV de yeguas
realizados = []
if EXCEL.exists():
    hojas = leer_excel_criadero(EXCEL)
    for hoja, sexo in SEXO_HOJA.items():
        for _, r in hojas.get(hoja, pd.DataFrame()).iterrows():
            if pd.isna(r.nombre):
                continue
            p.agregar(r.nombre, sexo, padre=_col(r, "padre"), madre=_col(r, "madre"), criadero="Santa Isabel",
                      andar=_col(r, "andar"), fecha_nacimiento=_fecha(_col(r, "fecha_nacimiento")), hoja=hoja)
    yeguas = [p.clave(n) for n in hojas["Yeguas"].nombre.dropna()]
    for hoja, col_fecha in (("Nacimientos", "fecha_nacimiento"), ("Embriones", "fecha")):
        for _, r in hojas.get(hoja, pd.DataFrame()).iterrows():
            if pd.isna(r.padre) or pd.isna(r.madre):
                continue
            realizados.append(dict(tipo=hoja, padre=p.agregar(r.padre, "M"), madre=p.agregar(r.madre, "F"),
                                   fecha=_fecha(_col(r, col_fecha)), sexo_cria=_col(r, "sexo")))
else:
    t = pd.read_csv(RAW / "yeguas_criadero_santa_isabel.csv")
    for _, r in t.iterrows():
        p.agregar(r.nombre, "F", padre=_col(r, "padre"), madre=r.madre, criadero="Santa Isabel")
    yeguas = [p.clave(n) for n in t.nombre]

# 3) Sementales candidatos
cands = pd.read_csv(RAW / "sementales_candidatos.csv")
sementales = [p.agregar(r.nombre_probable, "M", padre=_col(r, "padre"), madre=_col(r, "madre"))
              for _, r in cands.iterrows()]

print("Fuente del criadero:", EXCEL.name if EXCEL.exists() else "yeguas_criadero_santa_isabel.csv")
print("Resumen del pedigrí:", p.resumen())
print("\nNombres parecidos para revisar (no se fusionaron; si son el mismo caballo, agréguelos a alias_nombres.csv):")
for a in p.avisos:
    print("  ", a)
for c in p.conflictos:
    print("CONFLICTO:", c)

ped = p.para_modelo()


def cruce(s, m):
    return dict(endogamia_minima=round(coef_endogamia(ped, s, m), 4), evidencia=p.evidencia_cruce(s, m))


filas = [dict(semental=ped.at[s, "nombre"], yegua=ped.at[m, "nombre"],
              andar_yegua=ped.at[m, "andar"] if "andar" in ped else None, **cruce(s, m))
         for s in sementales for m in yeguas if s != m]
cruces = pd.DataFrame(filas).sort_values(["endogamia_minima", "semental"], ascending=[False, True])

OUT.mkdir(parents=True, exist_ok=True)
tabla = p.a_tabla()
tabla["completitud_2gen"] = tabla.id.map(lambda i: round(p.completitud(i), 3))
tabla.to_csv(OUT / "pedigri.csv", index=False)
cruces.to_csv(OUT / "cruces_candidatos.csv", index=False)

print(f"\nCruces candidatos: {len(cruces)}; con parentesco detectable: {(cruces.endogamia_minima > 0).sum()}")
print("Evidencia:", cruces.evidencia.value_counts().to_dict())
if "andar" in ped:
    otras = sorted(ped.loc[yeguas].query("andar != 'P3'").nombre)
    if otras:
        print(f"Ojo: {len(otras)} yeguas no son P3 (el modelo es solo P3):", ", ".join(otras))
print(cruces.head(15).to_string(index=False))

if realizados:
    r = pd.DataFrame(realizados)
    r = pd.concat([r, pd.DataFrame([cruce(a, b) for a, b in zip(r.padre, r.madre)])], axis=1)
    r.to_csv(OUT / "cruces_realizados.csv", index=False)
    altos = r[r.endogamia_minima >= 0.125]
    print(f"\nCruces ya realizados (nacimientos + embriones): {len(r)}; con endogamia >= 0.125: {len(altos)}")
    print(altos.sort_values("endogamia_minima", ascending=False).to_string(index=False))

print(f"\nGuardado en {OUT.relative_to(DATA.parent)}/: pedigri.csv, cruces_candidatos.csv"
      + (", cruces_realizados.csv" if realizados else ""))
