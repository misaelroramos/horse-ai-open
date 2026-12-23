import pandas as pd

from horse_ai.endogamia import coef_endogamia


def _ped(filas):
    return pd.DataFrame(filas, columns=["id", "padre_id", "madre_id"]).set_index("id")


def test_hermanos_completos_025():
    c = _ped([("P", None, None), ("M", None, None), ("A", "P", "M"), ("B", "P", "M")])
    assert abs(coef_endogamia(c, "A", "B") - 0.25) < 1e-9


def test_medios_hermanos_0125():
    c = _ped([("P", None, None), ("M1", None, None), ("M2", None, None), ("A", "P", "M1"), ("B", "P", "M2")])
    assert abs(coef_endogamia(c, "A", "B") - 0.125) < 1e-9


def test_padre_hija_025():
    c = _ped([("P", None, None), ("M", None, None), ("H", "P", "M")])
    assert abs(coef_endogamia(c, "P", "H") - 0.25) < 1e-9


def test_sin_parentesco_cero():
    c = _ped([("A", None, None), ("B", None, None)])
    assert coef_endogamia(c, "A", "B") == 0.0


def test_hijo_con_su_madre_025_aunque_la_madre_tenga_madre_conocida():
    # Regresión: la versión por caminos daba 0.3125 al contar caminos que repiten a la madre.
    c = _ped([("R", None, None), ("A", None, "R"), ("S", None, None), ("T", "S", "A")])
    assert abs(coef_endogamia(c, "T", "A") - 0.25) < 1e-9


def test_medios_hermanos_por_madre_con_abuela_conocida_0125():
    c = _ped([("R", None, None), ("A", None, "R"), ("S1", None, None), ("S2", None, None), ("T", "S1", "A"), ("L", "S2", "A")])
    assert abs(coef_endogamia(c, "T", "L") - 0.125) < 1e-9


def test_abuelo_comun_por_las_dos_lineas_0125():
    # Primos hermanos que comparten UN solo abuelo (G): F = 1/32 = 0.03125
    c = _ped([("G", None, None), ("H", None, None), ("P1", "G", None), ("P2", "G", None), ("S", None, "P1"), ("M", None, "P2")])
    assert abs(coef_endogamia(c, "S", "M") - 0.03125) < 1e-9
