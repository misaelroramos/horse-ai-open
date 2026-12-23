"""Pipeline de punta a punta sobre datos sintéticos: generar -> features -> líneas base vs XGBoost."""
import pandas as pd

from horse_ai.features import construir_dataset
from horse_ai.modelo import cobertura, dividir_por_padre, dividir_por_tiempo, entrenar_intervalos, evaluar
from horse_ai.synthetic import SynthConfig, generar

if __name__ == "__main__":
    cfg = SynthConfig(h2=0.35, seed=7)
    caballos, eventos, res = generar(cfg)
    df = construir_dataset(caballos, eventos, res)
    train, test = dividir_por_tiempo(df)
    print(f"potros con resultados: {len(df)}  train={len(train)}  test={len(test)}  (h2 real={cfg.h2})")
    m, imp = evaluar(train, test)
    print(pd.DataFrame(m).T.round(3).to_string())
    print("\nTop features XGBoost:")
    print(imp.head(8).round(3).to_string())

    print("\n--- Validación por línea paterna (sementales nunca vistos) ---")
    tr2, te2 = dividir_por_padre(df)
    m2, _ = evaluar(tr2, te2)
    print(pd.DataFrame(m2).T.round(3).to_string())

    print("\n--- Intervalos 80% (q10-q90), split temporal ---")
    print({k: round(v, 3) for k, v in cobertura(test.y, entrenar_intervalos(train, test)).items()})
