# horse.ai

**ES · EN** — [Español](#español) | [English](#english)

---

## Español

Asesoría genética basada en datos para criaderos de **caballo criollo colombiano**. Fase inicial: **Trocha Pura Colombiana (P3)**; después trote y galope, trocha y galope, y paso fino.

**Pregunta central:** dada una yegua y un semental candidato, ¿qué desempeño en pista cabe esperar de la cría, según el respaldo genético de su pedigrí, y con qué incertidumbre?

> Herramienta de apoyo a la decisión. Devuelve intervalos y un nivel de evidencia; **no garantiza resultados**.

### Estado
Los modelos se desarrollaron con **datos sintéticos** (heredabilidad conocida) y después se probaron con resultados reales de ferias de 2025 y 2026. **Los datos reales no se publican en este repo**; aquí solo hay código y cifras agregadas.

**Con resultados reales.** El predictor de campeones aprende con las ferias de 2025 y se mide en las de 2026, entre caballos que llegaron a puesto. "Título" incluye campeones y reservados.

| Caballos de 2026 | AUC (IC 95 %) | Con título en el 10 % mejor puntuado | Con título en el grupo |
|---|---|---|---|
| Todos (1.224) | 0,62 (0,58–0,66) | 29 % | 17 % |
| **Solo los que el modelo nunca había visto (698)** | **0,52 (0,45–0,59)** | **19 %** | **13 %** |

**Lo que cuenta es la segunda fila.** 526 de los 1.224 caballos ya estaban en el entrenamiento de 2025, y eso inflaba el primer resultado. En caballos nuevos, que es el caso de una cría por nacer, el modelo **casi no supera al azar** (0,50). Con validación por caballo sobre todas las temporadas, el AUC es 0,58 (0,55–0,61). Por ahora no sirve para elegir cruces por su probabilidad de título; mejorarlo es el siguiente paso.

[`docs/PREDICTOR.md`](docs/PREDICTOR.md) y el cuaderno todavía muestran la medición con todos los caballos.

**Con datos sintéticos:**

| Prueba (8 semillas, datos sintéticos) | XGBoost (Spearman) | Línea base clásica |
|---|---|---|
| Por tiempo | ~0.25 | ~0.12 |
| Por línea paterna | ~0.29 | ~0.09 |

Estos números validan el método, **no** predicen caballos reales.

### Qué hay
- `synthetic.py`: generador de pedigríes y resultados con heredabilidad conocida.
- `features.py`: variables de pedigrí **sin fuga de datos** (probado en `tests/test_fuga.py`).
- `endogamia.py`: coeficiente de Wright con el método tabular exacto.
- `modelo.py`: líneas base, XGBoost y cuantiles con calibración conformal (CQR).
- `blup.py`: modelo animal (BLUP), el método clásico de mejoramiento genético.
- `cruces.py`: calculadora de cruces con nivel de evidencia (baja/media/alta).
- `predictor_campeones.py`: probabilidad de título a partir de ferias reales (experimental, ver Estado).
- `ferias.py`, `ingesta.py`, `base_datos.py`: lectura de resultados y pedigríes, y carga a DuckDB.
- [`sql/sementales_por_premios.sql`](sql/sementales_por_premios.sql): análisis de sementales según los premios de sus crías.
- [`notebooks/horse_ai_colab.ipynb`](notebooks/horse_ai_colab.ipynb): recorrido del método con caballos simulados ([abrir en Colab](https://colab.research.google.com/drive/1Il0WjUXP_YQmx72dAKo27Fp7swoMb2Dv?usp=sharing)).

### Principios
- Un modelo por modalidad; no se mezclan.
- Validación por tiempo y por línea paterna, nunca aleatoria.
- Intervalos calibrados y aviso de evidencia escasa.
- Los datos reales no se publican (`data/` está ignorado).

### Uso
```bash
brew install uv libomp
uv venv --python 3.12 .venv && uv pip install -p .venv/bin/python -e . pytest
.venv/bin/python -m pytest
.venv/bin/python scripts/run_sintetico.py     # pipeline completo
.venv/bin/python scripts/validar_semillas.py  # validación con 8 semillas
.venv/bin/python scripts/demo_cruces.py       # calculadora de cruces (sintético)
```

### Base de datos local del criadero
`scripts/crear_base_datos.py` arma `data/criadero.duckdb` (ignorada por git) desde los CSV de `data/processed/` y, si existen, `data/raw/ferias/ferias.csv` y `resultados_ferias.csv` (plantillas en `docs/plantillas/`). Tablas: `ejemplares`, `pedigri`, `ferias`, `resultados_ferias`, `ranking_fedequinas`, `cruces`; vistas `v_pedigri`, `v_yeguas_santa_isabel`, `v_cruces`, `v_resultados`. Esquema en `src/horse_ai/esquema_criadero.sql`.
```bash
.venv/bin/python scripts/crear_base_datos.py   # recrea la base desde los CSV
duckdb -ui data/criadero.duckdb                # verla en el navegador (brew install duckdb)
duckdb data/criadero.duckdb < sql/sementales_por_premios.sql
```

---

## English

Data-driven genetic advisory for **Colombian Criollo horse** breeders. Initial scope: **Trocha Pura Colombiana (P3)**; later trote y galope, trocha y galope and paso fino.

**Core question:** given a mare and a candidate stallion, what track performance should the foal be expected to show, given the genetic backing of its pedigree, and with how much uncertainty?

> Decision-support tool. It returns intervals and an evidence level; it **does not guarantee outcomes**.

### Status
The models were developed on **synthetic data** (known heritability) and then tested on real show results from 2025 and 2026. **Real data is not published in this repo**; it only holds code and aggregate figures.

**On real results.** The champion predictor learns from 2025 shows and is tested on 2026, among horses that placed. "Title" includes champions and reserve champions.

| 2026 horses | AUC (95% CI) | Title winners in the model's top 10% | Title winners in the group |
|---|---|---|---|
| All (1,224) | 0.62 (0.58–0.66) | 29% | 17% |
| **Only horses the model had never seen (698)** | **0.52 (0.45–0.59)** | **19%** | **13%** |

**The second row is the one that counts.** 526 of the 1,224 horses were already in the 2025 training data, which inflated the first result. On new horses, which is the case of an unborn foal, the model is **barely better than chance** (0.50). With validation grouped by horse across all seasons, AUC is 0.58 (0.55–0.61). For now it should not be used to choose matings by title probability; improving it is the next step.

[`docs/PREDICTOR.md`](docs/PREDICTOR.md) and the notebook (both in Spanish) still show the measurement on all horses.

**On synthetic data:**

| Test (8 seeds, synthetic data) | XGBoost (Spearman) | Classic baseline |
|---|---|---|
| Time split | ~0.25 | ~0.12 |
| Sire-line split | ~0.29 | ~0.09 |

These numbers validate the method; they say nothing about real horses.

### Contents
- `synthetic.py`: pedigree/results generator with known heritability.
- `features.py`: pedigree features with **no data leakage** (tested in `tests/test_fuga.py`).
- `endogamia.py`: Wright inbreeding coefficient with the exact tabular method.
- `modelo.py`: baselines, XGBoost and quantiles with conformal calibration (CQR).
- `blup.py`: animal model (BLUP), the classic method in animal breeding.
- `cruces.py`: mating calculator with evidence level (low/medium/high).
- `predictor_campeones.py`: title probability learned from real shows (experimental, see Status).
- `ferias.py`, `ingesta.py`, `base_datos.py`: parsing of results and pedigrees, and loading into DuckDB.
- [`sql/sementales_por_premios.sql`](sql/sementales_por_premios.sql): stallion analysis based on their offspring's prizes.
- [`notebooks/horse_ai_colab.ipynb`](notebooks/horse_ai_colab.ipynb): walkthrough on simulated horses, in Spanish ([open in Colab](https://colab.research.google.com/drive/1Il0WjUXP_YQmx72dAKo27Fp7swoMb2Dv?usp=sharing)).

### Principles
- One model per gait; they are never mixed.
- Validation by time and by sire line, never random.
- Calibrated intervals and a warning when evidence is thin.
- Real data is never published (`data/` is git-ignored).

### Local stud database
`scripts/crear_base_datos.py` builds `data/criadero.duckdb` (git-ignored) from the CSVs in `data/processed/` plus, when present, `data/raw/ferias/ferias.csv` and `resultados_ferias.csv` (templates in `docs/plantillas/`). Open it with `duckdb -ui data/criadero.duckdb`.
