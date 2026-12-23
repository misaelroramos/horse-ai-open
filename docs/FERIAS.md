# Resultados de ferias 2025-2026 y cruces ganadores

Objetivo: saber qué cruces (padre x madre, y padre x abuelo materno) están ganando en pista,
para alimentar el pedigrí del modelo y comparar con los reproductores del criadero.

## Fuentes
| Fuente | Qué trae | Cómo se obtiene |
|---|---|---|
| Ranking Títulos Especiales Fedequinas (web) | Ejemplar del año, campeones jóvenes, mejor descendencia; reproductores y reproductoras con padre, madre, puntos e hijos | Tablas de fedequinas.org, copiadas a `data/raw/ferias/fedequinas_*_trocha_<fecha>.csv` |
| Posts de resultados de @fedequinas.oficial (Instagram) | Cada premio por feria y categoría con `(Padre X Madre)`, abuelo materno, propietario y montador | Textos de los posts guardados en `data/raw/ferias/instagram_fedequinas_posts.json` |
| Prensa (Agronegocios) | Grandes campeones por feria, sin padres | Solo para verificar |

Los datos reales quedan en `data/` (ignorado por git). En el repo solo va el código.

## Uso
```bash
.venv/bin/python scripts/ferias_cruces.py     # lee el JSON de posts y el Excel del criadero
.venv/bin/python scripts/crear_base_datos.py  # recarga la base DuckDB con ferias.csv y resultados_ferias.csv
```

`scripts/ferias_cruces.py` escribe:
- `data/raw/ferias/ferias.csv`, `resultados_ferias.csv`: formato de la base DuckDB (padre, madre y abuelo materno en `observaciones`).
- `data/raw/ferias/cruces_ferias.csv`: el cruce de cada ejemplar premiado.
- `data/processed/`: cruces ganadores, padres ganadores, nicks padre x abuelo materno, apariciones del criadero, pedigrí.

## Reglas y límites
- `src/horse_ai/ferias.py` solo toma ejemplares cuyo cruce viene escrito; nunca inventa padres. "No reportado" queda vacío.
- Mulares y asnales se descartan.
- `puntos_indicativos` es una escala propia (GC=10, GCR=8, CJ=7, C=6, CR=5, 1.º=4, ...), **no** el puntaje oficial.
- Las fechas de cada feria son las de publicación de los posts (aproximadas).
- Los nombres cortos del criadero ("Dorado", "Lucero") se emparejan con el nombre completo solo como sugerencia
  (`reproductores_criadero.csv`, columna `exacto`); la unión definitiva es por tabla de alias revisada.
- Ganar en feria depende también de cuántos hijos tiene cada padre en pista: un padre con 280 hijos gana más
  premios que uno con 15 aunque transmita menos. Comparar por premios por hijo, o usar el BLUP.
