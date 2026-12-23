import numpy as np
import pandas as pd

from horse_ai import predictor_campeones as pc


def _datos(n_padres=6, hijos=40, semilla=0):
    """Pedigrí y ferias sintéticos: el padre P0 da muchos más campeones que los demás."""
    rng = np.random.default_rng(semilla)
    ped, res = [], []
    for i in range(n_padres):
        ped.append(dict(id=f"P{i}", padre_id=None, madre_id=None))
        ped.append(dict(id=f"AM{i}", padre_id=None, madre_id=None))
    for i in range(n_padres):
        for j in range(hijos):
            hijo, madre = f"H{i}_{j}", f"M{i}_{j}"
            ped += [dict(id=madre, padre_id=f"AM{(i + j) % n_padres}", madre_id=None),
                    dict(id=hijo, padre_id=f"P{i}", madre_id=madre)]
            prob = 0.6 if i == 0 else 0.1
            for anio in (2025, 2026):
                res.append(dict(feria_id=f"F{anio}", ejemplar_id=hijo, andar="P3",
                                premio="GC" if rng.random() < prob else None))
    fer = pd.DataFrame([dict(feria_id="F2025", temporada=2025), dict(feria_id="F2026", temporada=2026)])
    return pd.DataFrame(res), fer, pd.DataFrame(ped)


def test_temporadas_marca_campeon_por_caballo_y_anio():
    res = pd.DataFrame([dict(feria_id="F2025", ejemplar_id="A", andar="P3", premio=None),
                        dict(feria_id="F2025", ejemplar_id="A", andar="P3", premio="GCR"),
                        dict(feria_id="F2025", ejemplar_id="B", andar="P1", premio="?")])
    fer = pd.DataFrame([dict(feria_id="F2025", temporada=2025)])
    ped = pd.DataFrame([dict(id="A", padre_id="P", madre_id="M"), dict(id="M", padre_id="AM", madre_id=None),
                        dict(id="B", padre_id=None, madre_id=None)])
    t = pc.temporadas(res, fer, ped).set_index("id")
    assert t.loc["A", "campeon"] == 1 and t.loc["B", "campeon"] == 0     # "?" no es título
    assert t.loc["A", "abuelo_materno"] == "AM" and t.loc["A", "nick"] == "P | AM"


def test_el_resultado_propio_no_entra_en_sus_variables():
    res, fer, ped = _datos()
    temp = pc.temporadas(res, fer, ped)
    t25 = temp[temp.temporada == 2025].reset_index(drop=True)
    x1 = pc.variables_fuera_de_pliegue(t25, ped)
    cambiado = t25.copy()
    cambiado["campeon"] = 1 - cambiado.campeon      # se invierten todas las etiquetas de un pliegue
    ids = t25.id.unique()
    pliegue = dict(zip(ids, np.random.default_rng(0).permutation(len(ids)) % 5))
    mismo = t25.id.map(pliegue) == 0
    cambiado.loc[~mismo, "campeon"] = t25.campeon[~mismo]
    x2 = pc.variables_fuera_de_pliegue(cambiado, ped)
    assert np.allclose(x1[mismo].tasa_padre, x2[mismo].tasa_padre)   # sus tasas no dependen de su etiqueta


def test_validar_encuentra_al_padre_que_da_campeones():
    res, fer, ped = _datos()
    v = pc.validar(pc.temporadas(res, fer, ped), ped)
    assert v.metricas_modelo["auc"] > 0.7
    assert v.metricas_modelo["auc"] > v.metricas_promedio["auc"]


def test_puntuar_cruces_da_probabilidad_y_alerta_de_consanguinidad():
    res, fer, ped = _datos()
    ped = pd.concat([ped, pd.DataFrame([dict(id="HIJA", padre_id="P0", madre_id="M0_0")])], ignore_index=True)
    temp = pc.temporadas(res, fer, ped)
    modelo = pc.entrenar(temp, ped)
    cruces = pd.DataFrame([dict(semental="P0", yegua="M1_1", andar="P3"),
                           dict(semental="P1", yegua="M1_1", andar="P3"),
                           dict(semental="P0", yegua="HIJA", andar="P3")])       # padre x hija
    out = pc.puntuar_cruces(cruces, temp, ped, modelo)
    assert out.prob_campeon.between(0, 1).all()
    assert out.prob_campeon[0] > out.prob_campeon[1]
    assert list(out.alerta_F) == ["ok", "ok", "descartar"] and out.F[2] == 0.25
