# Predictor de campeones

`src/horse_ai/predictor_campeones.py` y `scripts/predecir_campeones.py`.

**Qué predice.** Para un cruce semental × yegua, la probabilidad de que la cría gane un título de campeón
(GC, GCR, C, CJ, ...) en una temporada, **si llega a puesto en ferias**. La base solo tiene caballos que
quedaron entre los primeros, así que no mide cuántas crías de un semental llegan a pista.

**Con qué aprende.** Cada caballo en cada temporada de ferias (2.678 en 2025–2026). Usa solo el pedigrí
y a los parientes, nunca al propio caballo: tasa de campeones del padre, del abuelo materno, del nick
padre × abuelo materno y de la madre (encogidas hacia el promedio), cuántos hijos tiene cada uno en
pista, la consanguinidad F y el andar. Modelo: árboles XGBoost poco profundos con calibración sigmoide.

**Validación (2025 → 2026), con todos los caballos.** Se entrena con 2025 y se mide en 2026, con variables calculadas solo con 2025.

| | AUC | Brier | campeones en el 10 % mejor puntuado |
|---|---|---|---|
| Modelo | 0,62 (IC 95 % 0,58–0,66) | 0,137 | 29 % |
| Solo tasa del padre | 0,51 | 0,142 | 22 % |
| Promedio (17 %) | 0,50 | 0,141 | 17 % |

**En caballos nuevos casi no supera al azar.** 526 de los 1.224 caballos de 2026 ya estaban en el entrenamiento
de 2025, y eso infla la tabla de arriba. Separados:

| Caballos de 2026 | AUC | campeones en el 10 % mejor puntuado | base |
|---|---|---|---|
| Nuevos (698) | 0,52 (IC 95 % 0,45–0,59) | 19 % | 13 % |
| Repetidos de 2025 (526) | 0,68 | 42 % | 23 % |

Con validación por caballo sobre todas las temporadas, el AUC es 0,58 (0,55–0,61). Una cría por nacer es un caballo
nuevo, así que la probabilidad del modelo no sirve todavía para elegir cruces. La causa exacta de la diferencia sigue abierta.

Con todos los caballos, el quintil más alto promedia 28 % y en 2026 fue campeón el 27 %; el más bajo promedia 10 %
y fue el 9 %. Esa calibración tampoco debe extenderse a caballos nuevos.

**Consanguinidad.** `F_DESCARTE = 0,25` (hermanos, padre × hija) y `F_AVISO = 0,125`. Entre las dos el
cruce es válido con aviso.
