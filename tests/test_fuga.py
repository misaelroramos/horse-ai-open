"""Prueba anti-fuga: las features de un potro no pueden depender de información posterior a su nacimiento.

Para cada potro muestreado se recalculan sus features usando SOLO resultados con año <= año de nacimiento
y sin sus propios resultados. Deben ser idénticas a las del dataset completo.
También se verifica que la prueba tiene poder: con un índice filtrado a mala intención (futuro incluido) debe fallar.
"""
import numpy as np
import pandas as pd

from horse_ai.features import _Indice, construir_dataset, fila_features, preparar_resultados
from horse_ai.synthetic import SynthConfig, generar

COLS_IGNORAR = {"caballo_id", "padre_id", "anio_nac", "y", "n_res"}


def _preparar():
    c, e, r = generar(SynthConfig(seed=5, crias_por_generacion=50, n_generaciones=14))
    df = construir_dataset(c, e, r)
    rp = preparar_resultados(c, e, r)
    return c, rp, df


def _iguales(a: dict, b: pd.Series) -> bool:
    for k, v in a.items():
        w = b[k]
        if pd.isna(v) and pd.isna(w):
            continue
        if not np.isclose(v, w):
            return False
    return True


def test_features_no_usan_el_futuro_ni_al_propio_potro():
    c, rp, df = _preparar()
    muestra = df.sample(30, random_state=0)
    for _, fila in muestra.iterrows():
        t = int(fila.anio_nac)
        r_pasado = rp[(rp.anio <= t) & (rp.caballo_id != fila.caballo_id)]
        ix = _Indice(c, r_pasado)
        h = ix.c.loc[fila.caballo_id]
        rehecho = fila_features(ix, h.padre_id, h.madre_id, t, sexo=int(h.sexo == "M"), excluir=fila.caballo_id)
        assert _iguales(rehecho, fila), f"fuga detectada en {fila.caballo_id}"


def test_la_prueba_detecta_una_fuga_real():
    """Control positivo: si el índice sí ve todo el futuro, las features cambian para algún potro."""
    c, rp, df = _preparar()
    ix_completo = _Indice(c, rp)
    difiere = 0
    for _, fila in df.sample(60, random_state=1).iterrows():
        t = int(fila.anio_nac)
        r_pasado = rp[(rp.anio <= t) & (rp.caballo_id != fila.caballo_id)]
        ix = _Indice(c, r_pasado)
        h = ix.c.loc[fila.caballo_id]
        # fuga deliberada: calcular con resultados de todos los años posteriores
        con_futuro = fila_features(ix_completo, h.padre_id, h.madre_id, t + 20, sexo=int(h.sexo == "M"))
        if not _iguales(con_futuro, fila):
            difiere += 1
    assert difiere > 0
