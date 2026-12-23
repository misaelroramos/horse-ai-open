import numpy as np
import pandas as pd

from horse_ai.blup import ajustar_blup, inversa_parentesco


def test_ainv_coincide_con_inversa_de_A_en_pedigri_sin_endogamia():
    # P, M fundadores; A,B hijos de P x M (hermanos completos); C hijo de A x otra fundadora Q
    c = pd.DataFrame(
        [("P", None, None), ("M", None, None), ("Q", None, None), ("A", "P", "M"), ("B", "P", "M"), ("C", "A", "Q")],
        columns=["id", "padre_id", "madre_id"],
    )
    ainv, idx = inversa_parentesco(c)
    # A construida a mano: a_hijo = (a_p + a_m)/2 + mendel
    A = np.array([
        [1, 0, 0, .5, .5, .25],
        [0, 1, 0, .5, .5, .25],
        [0, 0, 1, 0, 0, .5],
        [.5, .5, 0, 1, .5, .5],
        [.5, .5, 0, .5, 1, .25],
        [.25, .25, .5, .5, .25, 1],
    ])
    assert np.allclose(ainv.toarray() @ A, np.eye(6), atol=1e-9)


def test_blup_da_mas_ebv_al_hijo_de_padres_con_buenos_resultados():
    c = pd.DataFrame(
        [("P", None, None), ("M", None, None), ("A", "P", "M"), ("B", "P", "M"), ("N", None, None), ("X", "N", "N")],
        columns=["id", "padre_id", "madre_id"],
    )
    # A y B (hijos de P) rinden alto; X (sin parentesco) rinde bajo. P y M sin resultados.
    y = pd.Series({"A": 1.5, "B": 1.2, "X": -1.0})
    n = pd.Series({"A": 3, "B": 3, "X": 3})
    ebv = ajustar_blup(c, y, n, h2=0.35)
    assert ebv["P"] > 0 > ebv["N"]
    assert ebv["A"] > ebv["X"]
