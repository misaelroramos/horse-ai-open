import numpy as np
from horse_ai.synthetic import SynthConfig, generar


def test_estructura_y_pedigri_valido():
    caballos, eventos, res = generar(SynthConfig(seed=1))
    ids = set(caballos.id)
    con_padres = caballos.dropna(subset=["padre_id"])
    assert con_padres.padre_id.isin(ids).all() and con_padres.madre_id.isin(ids).all()
    assert len(res) > 1000
    assert res.puesto.min() == 1


def test_heredabilidad_recuperable():
    # Regresión cría ~ promedio de padres sobre valor genético verdadero => pendiente ~ 1
    c, _, _ = generar(SynthConfig(seed=2))
    idx = c.set_index("id")
    h = c.dropna(subset=["padre_id"])
    mid = (idx.loc[h.padre_id, "a_verdadero"].values + idx.loc[h.madre_id, "a_verdadero"].values) / 2
    slope = np.polyfit(mid, h.a_verdadero.values, 1)[0]
    assert 0.85 < slope < 1.15


def test_puntaje_refleja_genetica():
    c, _, r = generar(SynthConfig(seed=3, h2=0.4))
    m = r.groupby("caballo_id").puntaje.mean()
    a = c.set_index("id").loc[m.index, "a_verdadero"]
    assert np.corrcoef(m, a)[0, 1] > 0.4
