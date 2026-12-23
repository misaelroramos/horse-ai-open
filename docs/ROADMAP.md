# Hoja de ruta
1. [ ] Esqueleto y especificación (esta fase)
2. [ ] Generador sintético de pedigrí y resultados con heredabilidad conocida
3. [ ] Línea base de cría animal (BLUP / media de progenie)
4. [ ] XGBoost con features de pedigrí, validación temporal y por línea
5. [ ] Intervalos de incertidumbre (cuantiles / conformal)
6. [ ] Ingesta de datos reales (vía exportación autorizada)
7. [ ] Reentrenamiento periódico al entrar datos nuevos
8. [ ] Redes (embeddings de pedigrí / GNN) si los datos lo justifican
9. [ ] Reporte por criadero / dashboard

## Hecho en Fase 3
- [x] Coeficiente de endogamia (Wright, conteo de caminos, 6 gen.) con pruebas: hermanos 0.25, medios hermanos 0.125, padre-hija 0.25
- [x] Calculadora avisa nivel de evidencia (baja/media/alta) según hijos evaluados del semental
- [x] Validación con 8 semillas: XGBoost Spearman 0.25-0.29 vs línea base 0.09-0.12 (scripts/validar_semillas.py)
- [ ] Pendiente: el generador no simula depresión endogámica, así que el modelo no puede aprenderla en sintéticos; probar con datos reales

## Comparación de modelos (sintéticos, 8 semillas) — Fase 4
- Techo teórico con pedigrí perfecto: Spearman 0.49 (scripts/techo_teorico.py). Los modelos logran 0.25-0.32.
- Ridge (lineal) >= XGBoost en sintéticos: esperable, el generador es aditivo-lineal. En datos reales puede haber no linealidad; no concluir aún.
- Ensamble ridge+HGB+XGB: mejor o igual en ambos splits. Medias "encogidas" (empirical Bayes) no aportaron a árboles.
- [ ] Siguiente: modelo mixto/BLUP real (matriz de parentesco A), validar con datos reales de Andares.

## BLUP (modelo animal) — Fase 5
- [x] `blup.py`: ecuaciones de Henderson con A^-1 (reglas de Quaas); verificado contra A construida a mano (tests/test_blup.py)
- Resultado honesto (8 semillas, sintéticos, Spearman): tiempo BLUP 0.32 / Ridge 0.30 / XGB 0.25; línea paterna BLUP 0.28 / Ridge 0.32 / XGB 0.30. Diferencias dentro del ruido entre semillas (sd 0.06-0.11).
- BLUP es robusto a h2 mal especificada (0.15 / 0.35 / 0.60 dan casi lo mismo).
- LECCIÓN DE FUGA: primera versión del BLUP en split por línea paterna daba 0.43-0.49 porque veía a los DESCENDIENTES de los potros de test (hijos nacen después). Al excluirlos baja a ~0.28. Regla: nunca usar fenotipos de descendientes del caballo a predecir.
- [ ] Siguiente: híbrido BLUP + ML (EBV fuera de muestra como feature), estimación de h2 por REML con datos reales.

## Ingesta de datos reales y corrección de endogamia — Fase 6
- [x] `ingesta.py`: normalización de nombres (acentos, (FC), TOTAL) y pedigrí con id = nombre normalizado. Nombres parecidos NO se fusionan: quedan como aviso.
- [x] `scripts/cargar_datos_reales.py`: arma pedigrí con Fedequinas + yeguas del criadero + sementales candidatos (data/raw, ignorado por git).
- BUG CORREGIDO: la endogamia por conteo de caminos contaba caminos que repiten un caballo (un semental x su madre daba 0.3125 en vez de 0.25). Ahora método tabular exacto, con 3 pruebas de regresión. Los tests previos no lo detectaron porque no tenían ancestro común más atrás.
- [x] Excel del criadero (`data/raw/santa_isabel.xlsx`): el script lee Yeguas, Caballos, Ventas, Nacimientos y Embriones. Nombres cortos ("Dorado", "Viento Sur") se unen solo vía `data/raw/alias_nombres.csv` (revisión humana).
- [x] Salidas en `data/processed/`: pedigri.csv (con completitud a 2 generaciones), cruces_candidatos.csv y cruces_realizados.csv, con nivel de evidencia (baja/media/alta). Con evidencia baja, un 0 es "no se sabe".
