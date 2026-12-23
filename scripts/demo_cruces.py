"""Demo (DATOS SINTÉTICOS): calibración del intervalo + ranking de sementales para una yegua."""
import numpy as np
import pandas as pd

from horse_ai.cruces import ranking_sementales
from horse_ai.features import construir_dataset, crear_indice
from horse_ai.modelo import ModeloCruces, cobertura, dividir_por_tiempo
from horse_ai.synthetic import SynthConfig, generar

caballos, eventos, res = generar(SynthConfig(h2=0.35, seed=7))
df = construir_dataset(caballos, eventos, res)
train, test = dividir_por_tiempo(df)

mc = ModeloCruces(alpha=0.2).entrenar(train)
p = mc.predecir(test)
print("Calibración conformal (objetivo 80%):", {k: round(v, 3) for k, v in cobertura(test.y, p[["inferior", "mediana", "superior"]].to_numpy()).items()})
print(f"Ajuste aplicado al intervalo: +/- {mc.ajuste:.3f}")

ix = crear_indice(caballos, eventos, res)
anio = int(caballos.anio_nac.max()) + 1
vivos = caballos[(caballos.anio_nac <= anio - 4) & (caballos.anio_nac >= anio - 16)]
yegua = vivos[vivos.sexo == "F"].sort_values("a_verdadero").iloc[-1].id  # una yegua con buen valor genético
padres = vivos[vivos.sexo == "M"].sample(8, random_state=1).id.tolist()
print(f"\nYegua {yegua}, año de cría {anio}. Candidatos a semental:")
r = ranking_sementales(mc, ix, yegua, padres, anio)
r["a_verdadero_semental"] = caballos.set_index("id").loc[r.index, "a_verdadero"].round(2)  # solo posible en sintéticos
print(r.to_string())
print("\nCorrelación (orden del modelo vs mérito genético real del semental):",
      round(pd.Series(range(len(r)))[::-1].reset_index(drop=True).corr(r["a_verdadero_semental"].reset_index(drop=True), method="spearman"), 2))
