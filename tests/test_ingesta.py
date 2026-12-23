from horse_ai.endogamia import coef_endogamia
from horse_ai.ingesta import Pedigri, normalizar_nombre


def test_normaliza_acentos_parentesis_y_total():
    assert normalizar_nombre("FARÓN DE PRUEBA") == normalizar_nombre("Faron de Prueba (FC)") == "FARON DE PRUEBA"
    assert normalizar_nombre("Total FOGATA DE PRUEBA") == "FOGATA DE PRUEBA"
    assert normalizar_nombre("MAREA DE LAS PRUEBAS(FC)(AVID*000*000*000") == "MAREA DE LAS PRUEBAS"
    assert normalizar_nombre("  PROMESA DEL ENSAYO T.E ") == "PROMESA DEL ENSAYO TE"
    assert normalizar_nombre("Titán de Valle Demo FC") == normalizar_nombre("TITAN DE VALLE DEMO (FC)")


def test_mismo_caballo_con_distinta_escritura_es_un_solo_id():
    p = Pedigri()
    a = p.agregar("Dorado de Mi Ejemplo", "M", padre="EJEMPLO (FC)", madre="CANCION FICTICIA")
    b = p.agregar("DORADO DE MI EJEMPLO (FC)")
    assert a == b and len(p.caballos) == 3


def test_nombres_parecidos_no_se_fusionan_pero_avisan():
    p = Pedigri()
    p.agregar("Avatar de Valle Demo")
    p.agregar("Avatar de Valle Dmo")
    assert len(p.caballos) == 2          # no se fusionan solos
    assert len(p.avisos) == 1            # pero queda para revisión humana


def test_conflicto_de_padre_se_registra_y_conserva_el_primero():
    p = Pedigri()
    p.agregar("Hija", "F", padre="Padre Uno")
    p.agregar("Hija", padre="Padre Dos")
    assert p.caballos["HIJA"]["padre_id"] == "PADRE UNO" and len(p.conflictos) == 1


def test_endogamia_de_medios_hermanos_desde_pedigri_real():
    p = Pedigri()
    p.agregar("Titan", "M", padre="Viento Sur", madre="Aurora")
    p.agregar("Lucero", "F", padre="Otro Padre", madre="Aurora")
    f = coef_endogamia(p.para_modelo(), "TITAN", "LUCERO")
    assert abs(f - 0.125) < 1e-9


def test_alias_une_nombre_corto_con_el_completo(tmp_path):
    from horse_ai.ingesta import cargar_alias
    f = tmp_path / "alias.csv"
    f.write_text("alias,nombre,nota\nDorado,DORADO DE MI EJEMPLO (FC),\nViento Sur,Viento Sur de Finca Demo,\n")
    p = Pedigri(cargar_alias(f))
    p.agregar("Dorado de Mi Ejemplo", "M", padre="EJEMPLO (FC)")
    hija = p.agregar("Nube Demo", "F", padre="Dorado", madre="Aurora")
    assert p.caballos[hija]["padre_id"] == "DORADO DE MI EJEMPLO"
    assert p.clave("viento sur") == "VIENTO SUR DE FINCA DEMO"
    assert len(p.caballos) == 4


def test_completitud_y_evidencia_del_cruce():
    p = Pedigri()
    p.agregar("Semental", "M", padre="P1", madre="M1")
    for x, (s, d) in {"P1": ("A", "B"), "M1": ("C", "D")}.items():
        p.agregar(x, padre=s, madre=d)
    p.agregar("Yegua", "F", madre="M2")
    assert p.completitud("SEMENTAL") == 1.0 and p.completitud("YEGUA") == 1 / 6
    assert p.evidencia_cruce("SEMENTAL", "YEGUA") == "baja"
    p.agregar("Yegua", padre="P2")
    assert p.evidencia_cruce("SEMENTAL", "YEGUA") == "media"
    for x, (s, d) in {"P2": ("E", "F"), "M2": ("G", "H")}.items():
        p.agregar(x, padre=s, madre=d)
    assert p.evidencia_cruce("SEMENTAL", "YEGUA") == "alta"


def test_lee_excel_del_criadero_con_encabezado_en_fila_2(tmp_path):
    import pandas as pd
    import pytest
    pytest.importorskip("openpyxl")
    from horse_ai.ingesta import leer_excel_criadero
    f = tmp_path / "criadero.xlsx"
    yeguas = pd.DataFrame([[1, "Aurora", "Rosa", "Lejano", "2010-01-01", 100, "P3"], [None] * 7],
                          columns=["", "Nombre", "Madre", "Padre", "Fecha de Nacimiento", "Meses", "Andar"])
    with pd.ExcelWriter(f) as w:
        yeguas.to_excel(w, sheet_name="Yeguas", startrow=1, index=False)
        pd.DataFrame({"x": [1]}).to_excel(w, sheet_name="Pajillas", index=False)
    hojas = leer_excel_criadero(f)
    assert list(hojas) == ["Yeguas"]
    t = hojas["Yeguas"]
    assert len(t) == 1 and {"nombre", "madre", "padre", "fecha_nacimiento", "andar"} <= set(t.columns)
    assert t.at[0, "padre"] == "Lejano"
