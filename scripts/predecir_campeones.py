"""Entrena el predictor de campeones con los resultados de ferias y puntúa los cruces de Santa Isabel.

Uso:
    .venv/bin/python scripts/crear_base_datos.py      # primero, la base al día
    .venv/bin/python scripts/predecir_campeones.py    # valida (2025 -> 2026), entrena con todo y puntúa
    .venv/bin/python scripts/predecir_campeones.py --sementales "Kain de mi Capricho;Rey de Reyes de la Gloria"

Escribe data/processed/prob_campeon_cruces.csv: cada yegua de Santa Isabel con cada semental de
data/raw/sementales_candidatos.csv (o los padres con más hijos en pista si no existe), con la probabilidad
de que la cría sea campeona si llega a puesto en ferias, la consanguinidad F y su alerta.
"""
import argparse
from pathlib import Path

import duckdb
import pandas as pd

from horse_ai import predictor_campeones as pc
from horse_ai.ingesta import normalizar_nombre

DATA = Path(__file__).resolve().parents[1] / "data"
ap = argparse.ArgumentParser()
ap.add_argument("--sementales", help="nombres separados por ';' que se suman a sementales_candidatos.csv")
args = ap.parse_args()

con = duckdb.connect(str(DATA / "criadero.duckdb"), read_only=True)
res = con.execute("SELECT * FROM resultados_ferias").df()
fer = con.execute("SELECT * FROM ferias").df()
ped = con.execute("SELECT id, padre_id, madre_id FROM pedigri").df()
ej = con.execute("SELECT * FROM ejemplares").df()

temp = pc.temporadas(res, fer, ped)
v = pc.validar(temp, ped)
print("Validación: entrena con 2025, mide en 2026")
for nombre, m in [("modelo", v.metricas_modelo), ("solo el padre", v.metricas_solo_padre),
                  ("promedio", v.metricas_promedio)]:
    print(f"  {nombre:<14} AUC {m['auc']:.3f}  log loss {m['log_loss']:.3f}  Brier {m['brier']:.4f}  "
          f"campeones en el 10% mejor puntuado {m['tasa_top10']:.1%} (base {m['tasa_base']:.1%})")
print("\nCalibración por quintil (probabilidad media vs campeones reales):")
print(v.calibracion.to_string(float_format=lambda x: f"{x:.3f}"))

modelo = pc.entrenar(temp, ped)
yeguas = ej[(ej.criadero == "Santa Isabel") & (ej.sexo == "F") & (ej.hoja_origen == "Yeguas")]
cand = DATA / "raw" / "sementales_candidatos.csv"
if cand.exists():
    padres = set(temp.padre.dropna())

    def resolver(nombre):
        k = normalizar_nombre(nombre)
        if k in padres:
            return k
        parecidos = [p for p in padres if p.startswith(k + " ")]   # "Diamante Caotico" -> "... DE SALEM"
        return max(parecidos, key=lambda p: (temp.padre == p).sum()) if parecidos else None

    nombres = list(pd.read_csv(cand).nombre_probable.dropna())
    nombres += args.sementales.split(";") if args.sementales else []
    sementales = sorted({r for r in map(resolver, nombres) if r})
else:
    sementales = temp.padre.value_counts().head(20).index.tolist()
cruces = pd.DataFrame([dict(semental=s, yegua=y, andar=a or "P3")
                       for s in sementales for y, a in zip(yeguas.id, yeguas.andar)])
out = pc.puntuar_cruces(cruces, temp, ped, modelo).sort_values(["yegua", "prob_campeon"], ascending=[True, False])
destino = DATA / "processed" / "prob_campeon_cruces.csv"
out.to_csv(destino, index=False)
print(f"\n{len(out)} cruces puntuados en {destino.relative_to(DATA.parent)}")
