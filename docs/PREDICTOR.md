# Predictor de campeones

`src/horse_ai/predictor_campeones.py` y `scripts/predecir_campeones.py`.

**Qué predice.** Para un cruce semental × yegua, la probabilidad de que la cría gane un título de campeón
(GC, GCR, C, CJ, ...) en una temporada, **si llega a puesto en ferias**. La base solo tiene caballos que
quedaron entre los primeros, así que no mide cuántas crías de un semental llegan a pista.

**Con qué aprende.** Cada caballo en cada temporada de ferias (2.678 en 2025–2026). Usa solo el pedigrí
y a los parientes, nunca al propio caballo: tasa de campeones del padre, del abuelo materno, del nick
padre × abuelo materno y de la madre (encogidas hacia el promedio), cuántos hijos tiene cada uno en
pista, la consanguinidad F y el andar. Modelo: árboles XGBoost poco profundos con calibración sigmoide.

**Validación (2025 → 2026).** Se entrena con 2025 y se mide en 2026, con variables calculadas solo con 2025.

| | AUC | Brier | campeones en el 10 % mejor puntuado |
|---|---|---|---|
| Modelo | 0,62 (IC 95 % 0,58–0,66) | 0,137 | 29 % |
| Solo tasa del padre | 0,51 | 0,142 | 22 % |
| Promedio (17 %) | 0,50 | 0,141 | 17 % |

Las probabilidades están calibradas: el quintil más alto promedia 28 % y en 2026 fue campeón el 27 %;
el más bajo promedia 10 % y fue el 9 %. Es una señal real pero modesta: el pedigrí ordena, no adivina.

**Consanguinidad.** `F_DESCARTE = 0,25` (hermanos, padre × hija) y `F_AVISO = 0,125`. Entre las dos el
cruce es válido con aviso.
