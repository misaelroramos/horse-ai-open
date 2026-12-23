import duckdb
import pandas as pd
import pytest

from horse_ai.base_datos import construir_base


@pytest.fixture
def data(tmp_path):
    proc, ferias = tmp_path / "processed", tmp_path / "raw" / "ferias"
    proc.mkdir(parents=True)
    ferias.mkdir(parents=True)
    pd.DataFrame([
        dict(id="TITAN DE VALLE DEMO", nombre="TITAN DE VALLE DEMO (FC)", sexo="M", padre_id="VIENTO SUR",
             madre_id="AURORA", andar="P3", criadero="Santa Isabel", fecha_nacimiento="2012-01-01", hoja="Caballos",
             completitud_2gen=0.5),
        dict(id="AURORA", nombre="Aurora", sexo="F", criadero="Santa Isabel", andar="P3", hoja="Yeguas"),
        dict(id="LUCERO", nombre="Lucero", sexo="F", padre_id="DORADO", madre_id="AURORA", andar="P3",
             criadero="Santa Isabel", hoja="Yeguas"),
    ]).to_csv(proc / "pedigri.csv", index=False)   # VIENTO SUR y DORADO no tienen fila propia
    pd.DataFrame([dict(semental="TITAN DE VALLE DEMO (FC)", yegua="Lucero", andar_yegua="P3",
                       endogamia_minima=0.125, evidencia="media")]).to_csv(proc / "cruces_candidatos.csv", index=False)
    pd.DataFrame([dict(tipo="Nacimientos", padre="TITAN DE VALLE DEMO", madre="AURORA", fecha="2020-01-01",
                       sexo_cria="Hembra", endogamia_minima=0.25, evidencia="media"),
                  dict(tipo="Embriones", padre="DESCONOCIDO", madre="AURORA", fecha="2024-01-02",
                       sexo_cria=None, endogamia_minima=0.0, evidencia="baja")]
                 ).to_csv(proc / "cruces_realizados.csv", index=False)
    pd.DataFrame([dict(feria_id="2025-medellin", nombre="Feria de las Flores", ciudad="Medellín",
                       fecha_inicio="2025-08-01")]).to_csv(ferias / "ferias.csv", index=False)
    pd.DataFrame([dict(feria_id="2025-medellin", ejemplar="Titan de Valle Demo", categoria="Caballos",
                       puesto=1, premio="Campeón"),
                  dict(feria_id="2025-medellin", ejemplar="Otro Caballo", categoria="Caballos", puesto=2)]
                 ).to_csv(ferias / "resultados_ferias.csv", index=False)
    pd.DataFrame([dict(categoria="EJEMPLAR_ANIO_HEMBRA", puesto=1, ejemplar="LUCERO", puntos=300)]
                 ).to_csv(ferias / "fedequinas_ranking_trocha_2026-12-04.csv", index=False)
    return tmp_path


def test_construye_todas_las_tablas(data):
    r = construir_base(data, data / "c.duckdb")
    assert r["filas"] == dict(ejemplares=5, pedigri=5, cruces=2, ferias=1, resultados_ferias=2, ranking_fedequinas=1)
    assert r["cruces_sin_id"] == ["DESCONOCIDO x AURORA"]
    assert r["resultados_sin_reconocer"] == ["Otro Caballo"]


def test_nombres_se_resuelven_a_ids_y_vistas_funcionan(data):
    construir_base(data, data / "c.duckdb")
    con = duckdb.connect(str(data / "c.duckdb"), read_only=True)
    assert con.execute("SELECT padre, madre FROM v_pedigri WHERE nombre = 'Lucero'").fetchone() == ("DORADO", "Aurora")
    assert con.execute("SELECT ejemplar_id FROM resultados_ferias WHERE puesto = 1").fetchone()[0] == \
        "TITAN DE VALLE DEMO"
    assert con.execute("SELECT temporada FROM ferias").fetchone()[0] == 2025
    assert con.execute("SELECT tipo, padre_id, madre_id FROM cruces ORDER BY cruce_id").fetchall() == [
        ("candidato", "TITAN DE VALLE DEMO", "LUCERO"), ("nacimiento", "TITAN DE VALLE DEMO", "AURORA")]
    assert con.execute("SELECT count(*) FROM v_yeguas_santa_isabel").fetchone()[0] == 2


def test_recargar_reemplaza_sin_duplicar(data):
    construir_base(data, data / "c.duckdb")
    r = construir_base(data, data / "c.duckdb")
    assert r["filas"]["cruces"] == 2


def test_resultado_con_feria_inexistente_falla(data):
    t = pd.read_csv(data / "raw/ferias/resultados_ferias.csv")
    t.loc[0, "feria_id"] = "no-existe"
    t.to_csv(data / "raw/ferias/resultados_ferias.csv", index=False)
    with pytest.raises(ValueError, match="no-existe"):
        construir_base(data, data / "c.duckdb")


def test_pedigri_de_ferias_agrega_caballos_y_llena_huecos_sin_pisar(data):
    pd.DataFrame([
        dict(id="AURORA", nombre="AURORA", sexo="F", padre_id="LEJANO", madre_id=None),       # llena hueco
        dict(id="LUCERO", nombre="LUCERO", sexo="F", padre_id="OTRO", madre_id="AURORA"),    # conflicto
        dict(id="OTRO CABALLO", nombre="Otro Caballo FC", sexo="M", padre_id=None, madre_id=None),
    ]).to_csv(data / "processed" / "pedigri_ferias.csv", index=False)
    r = construir_base(data, data / "c.duckdb")
    assert r["resultados_sin_reconocer"] == []          # "Otro Caballo" ahora está en el pedigrí
    assert r["conflictos_pedigri"] == ["LUCERO: padre_id DORADO (se dejó) vs OTRO (ferias)"]
    con = duckdb.connect(str(data / "c.duckdb"), read_only=True)
    assert con.execute("SELECT padre_id FROM pedigri WHERE id = 'AURORA'").fetchone()[0] == "LEJANO"
    assert con.execute("SELECT padre_id FROM pedigri WHERE id = 'LUCERO'").fetchone()[0] == "DORADO"
    assert con.execute("SELECT nombre FROM ejemplares WHERE id = 'AURORA'").fetchone()[0] == "Aurora"


def test_pedigri_web_agrega_madre_y_abuelo_materno_con_alias(data):
    (data / "raw" / "alias_nombres.csv").write_text("alias,nombre\nGran Demo,GRAN DEMO DE VALLE DEMO\n")
    pd.DataFrame([dict(ejemplar="Gran Demo", padre="Elegante de la Prueba", madre="Campana de Valle Demo",
                       abuelo_materno="Titan de Valle Demo (FC)")]
                 ).to_csv(data / "raw" / "ferias" / "pedigri_sementales_web_2026-12-20.csv", index=False)
    construir_base(data, data / "c.duckdb")
    con = duckdb.connect(str(data / "c.duckdb"), read_only=True)
    assert con.execute("SELECT padre_id, madre_id FROM pedigri WHERE id = 'GRAN DEMO DE VALLE DEMO'").fetchone() == \
        ("ELEGANTE DE LA PRUEBA", "CAMPANA DE VALLE DEMO")
    assert con.execute("SELECT padre_id FROM pedigri WHERE id = 'CAMPANA DE VALLE DEMO'").fetchone()[0] == \
        "TITAN DE VALLE DEMO"


def test_pedigri_andares_pisa_padre_y_madre_y_agrega_abuelos(data):
    pd.DataFrame([dict(ejemplar="Aurora de B&C", padre="Lejano de San Demo", madre="Rosa de los Ensayos"),
                  dict(ejemplar="Lucero", padre="Marea de Valle Demo", madre="Aurora de B&C"),
                  dict(ejemplar="Lejano de San Demo", padre="Bronce de la Prueba", madre="Fuente de San Demo")]
                 ).to_csv(data / "raw" / "pedigri_andares_2026-12-21.csv", index=False)
    (data / "raw" / "alias_nombres.csv").write_text("alias,nombre\nAurora,AURORA DE B&C\n")
    r = construir_base(data, data / "c.duckdb")
    assert "LUCERO: padre_id DORADO -> MAREA DE VALLE DEMO (se cambió por Andares)" in r["conflictos_pedigri"]
    con = duckdb.connect(str(data / "c.duckdb"), read_only=True)
    assert con.execute("SELECT padre_id, madre_id FROM pedigri WHERE id = 'LUCERO'").fetchone() == \
        ("MAREA DE VALLE DEMO", "AURORA DE B C")
    assert con.execute("SELECT madre_id FROM pedigri WHERE id = 'AURORA DE B C'").fetchone()[0] == \
        "ROSA DE LOS ENSAYOS"
    assert con.execute("SELECT nombre FROM ejemplares WHERE id = 'AURORA DE B C'").fetchone()[0] == "Aurora"
    assert con.execute("SELECT padre_id FROM pedigri WHERE id = 'LEJANO DE SAN DEMO'").fetchone()[0] == \
        "BRONCE DE LA PRUEBA"


def test_resultado_sin_nombre_se_omite_y_se_cuenta(data):
    t = pd.read_csv(data / "raw/ferias/resultados_ferias.csv")
    t.loc[1, "ejemplar"] = None
    t.to_csv(data / "raw/ferias/resultados_ferias.csv", index=False)
    r = construir_base(data, data / "c.duckdb")
    assert r["filas"]["resultados_ferias"] == 1 and r["resultados_sin_nombre"] == 1


def test_alias_encadenados_unen_al_mismo_caballo(data):
    (data / "raw" / "alias_nombres.csv").write_text(
        "alias,nombre\nDorado,DORADO DE MI EJEMPLO\nDorado de Mi Ejemplo,DORADO DE MI EJEMPLO OFICIAL\n")
    construir_base(data, data / "c.duckdb")
    con = duckdb.connect(str(data / "c.duckdb"), read_only=True)
    assert con.execute("SELECT padre_id FROM pedigri WHERE id = 'LUCERO'").fetchone()[0] == "DORADO DE MI EJEMPLO OFICIAL"
    assert con.execute("SELECT count(*) FROM ejemplares WHERE id LIKE 'DORADO%'").fetchone()[0] == 1
