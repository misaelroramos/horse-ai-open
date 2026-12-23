"""Crea o recarga la base local del criadero: data/criadero.duckdb (ignorada por git).

Uso:
    .venv/bin/python scripts/cargar_datos_reales.py   # primero, si cambiaron los datos crudos
    .venv/bin/python scripts/crear_base_datos.py      # luego, recrea la base desde los CSV

Para verla:
    duckdb -ui data/criadero.duckdb                   # interfaz web en el navegador
    duckdb data/criadero.duckdb "SELECT * FROM v_yeguas_santa_isabel"
"""
import sys
from pathlib import Path

from horse_ai.base_datos import BaseEnUso, construir_base

DATA = Path(__file__).resolve().parents[1] / "data"
DESTINO = DATA / "criadero.duckdb"

try:
    r = construir_base(DATA, DESTINO)
except BaseEnUso as e:
    sys.exit(str(e))

print(f"Base creada: {DESTINO.relative_to(DATA.parent)}")
for tabla, n in r["filas"].items():
    print(f"  {tabla:<20} {n:>5} filas")
if r["cruces_sin_id"]:
    print("\nCruces omitidos porque un nombre no está en el pedigrí:", *r["cruces_sin_id"], sep="\n  ")
if r["resultados_sin_nombre"]:
    print(f"\nResultados omitidos por no tener nombre de caballo: {r['resultados_sin_nombre']}")
if r["resultados_sin_reconocer"]:
    print("\nEjemplares de ferias que no están en el pedigrí (quedan con ejemplar_id vacío):",
          *r["resultados_sin_reconocer"], sep="\n  ")
if r["conflictos_pedigri"]:
    print("\nPadres o madres distintos entre fuentes de pedigrí (se dejó el de la fuente con prioridad):",
          *r["conflictos_pedigri"], sep="\n  ")
