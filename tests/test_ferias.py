"""Parser de posts de resultados. Nombres inventados: en el repo no van datos reales."""
import pandas as pd

from horse_ai.ferias import parsear_post, parsear_posts, resumen_cruces

POST = '''1,000 likes, 2 comments - cuenta.demo el February 28, 2026: "EXPOSICIÓN DEMO EQUINA
FERIA DEMO 2026
‎.
Sábado 28 de febrero
‎.
TROCHA COLOMBIANA
Gran Campeonato Yeguas
.
GC ESTRELLA DEL VALLE
(Trueno del Norte FC X Brisa del Sur)
AM. Relámpago FC
Propietario: Criadero Demo S.A.S
Montador: Juan Demo
.
GCR LUNA DEL VALLE
(Trueno del Norte FC X Aurora Demo)
AM. Cometa
Propietario: Otro Criadero
.
1 SIN CRUCE PUBLICADO
Propietario: Nadie
.
PASO FINO
Categoría Potrancas 24 a 27 meses
C TORMENTA DEMO (Ventarrón X Brisa del Sur)
"'''


def test_extrae_cruce_abuelo_y_personas():
    r = parsear_post(POST, "u1")
    assert [x.ejemplar for x in r] == ["ESTRELLA DEL VALLE", "LUNA DEL VALLE", "TORMENTA DEMO"]
    gc = r[0]
    assert (gc.titulo, gc.padre, gc.madre, gc.abuelo_materno) == ("GC", "Trueno del Norte FC", "Brisa del Sur", "Relámpago FC")
    assert gc.propietario == "Criadero Demo S.A.S" and gc.montador == "Juan Demo"
    assert gc.modalidad == "trocha" and gc.categoria == "Gran Campeonato Yeguas"
    assert gc.fecha_post == "February 28, 2026" and gc.evento.startswith("EXPOSICIÓN DEMO")


def test_cambio_de_modalidad_y_cruce_en_la_misma_linea():
    r = parsear_post(POST)[-1]
    assert (r.modalidad, r.categoria, r.titulo) == ("paso_fino", "Categoría Potrancas 24 a 27 meses", "C")
    assert (r.padre, r.madre) == ("Ventarrón", "Brisa del Sur")


def test_sin_cruce_no_se_inventa_nada():
    assert all(x.ejemplar != "SIN CRUCE PUBLICADO" for x in parsear_post(POST))


def test_tabla_resumen_por_padre_cuenta_ejemplares_distintos():
    df = parsear_posts([{"url": "a", "texto": POST}, {"url": "b", "texto": POST}])  # post repetido no duplica
    assert len(df) == 3
    t = resumen_cruces(df, ("padre_id",)).set_index("padre_id")
    assert t.loc["TRUENO DEL NORTE", "ejemplares_distintos"] == 2
    assert t.loc["TRUENO DEL NORTE", "gran_campeonatos"] == 1


def test_formato_base_datos():
    from horse_ai.ferias import a_cruces, a_formato_base
    df = parsear_posts([{"url": "a", "texto": POST}])
    ferias, res = a_formato_base(df)
    assert len(ferias) == 1 and ferias.fecha_inicio[0] == "2026-02-28" and ferias.temporada[0] == 2026
    assert ferias.feria_id[0] == "exposicion-demo-equina-feria-demo-2026"  # sin repetir el año
    assert set(res.feria_id) <= set(ferias.feria_id)
    assert list(res.andar) == ["P3", "P3", "P1"]
    assert res.premio[0] == "GC" and pd.isna(res.puesto[0])
    assert "padre: Trueno del Norte FC | madre: Brisa del Sur | abuelo materno: Relámpago FC" == res.observaciones[0]
    assert len(a_cruces(df)) == 3


POST_2 = '''10 likes, 0 comments - cuenta.demo el October 27, 2025: "MUNDIAL DEMO
Sede Demo - Ciudad
.
Lunes 27 de octubre
.
Evento: Dueños Montados
Grado Nacional
.
TROCHA COLOMBIANA
Yeguas de 78 a 100 meses
.
CJ CANELA DEMO
(Padre Demo X Madre Demo AM Abuelo Demo)
Amazona: Ana Demo
.
1 SIN MADRE
(Padre Demo X No Reportado)
"'''


def test_variantes_cj_am_dentro_subevento_y_no_reportado():
    r = parsear_post(POST_2)
    assert len(r) == 1
    x = r[0]
    assert (x.titulo, x.madre, x.abuelo_materno, x.montador) == ("CJ", "Madre Demo", "Abuelo Demo", "Ana Demo")
    assert (x.subevento, x.grado, x.categoria) == ("Dueños Montados", "Nacional", "Yeguas de 78 a 100 meses")


def test_mulares_se_ignoran():
    assert parsear_post('1 likes - c el May 1, 2025: "FERIA\nEvento Especial: Mulares\nPASO FINO\n1 GL\n(Napolitano X Burra)"') == []


def test_variantes_gcm_y_am_con_barra():
    from horse_ai.ferias import es_gran_campeon, puntos_titulo
    t = '1 likes - c el November 2, 2025: "MUNDIAL DEMO\n.\nYEGUAS PERFORMANCE\nGran Campeonato\n.\n' \
        'GCMR ROSA DEMO\n(Padre Demo FC X Cima / AM. Abuelo Demo)\n"'
    x = parsear_post(t)[0]
    assert (x.titulo, x.madre, x.abuelo_materno) == ("GCMR", "Cima", "Abuelo Demo")
    assert not es_gran_campeon("GCMR") and es_gran_campeon("GCMP") and puntos_titulo("GCMR") == 8


FICHA = """🏆 **GRAN CAMPEÓN JOVEN**

**ESTRELLA 123 DE DEMO**

Padre: PADRE DEMO (FC)
Madre: MADRE DEMO
Propietario: CRIADERO DEMO
Criadero: DEMO
Montador: JUAN DEMO

🥈 **GRAN CAMPEÓN JOVEN RESERVADO**

**LUNA DEMO**

Padre: OTRO PADRE
Madre: OTRA MADRE (HOMOLOGADO PFHA-1)
Montador: ANA DEMO (verificar)

🥉 **PRIMER FINALISTA**
**SIN MADRE DEMO**
Padre: PADRE DEMO
"""


def test_formato_ficha_padre_madre():
    from horse_ai.ferias import parsear_post_fichas
    r = parsear_post_fichas(FICHA, "u", "Feria demo", "November 7, 2026")
    assert [(x.titulo, x.ejemplar, x.padre, x.madre) for x in r] == [
        ("GC", "ESTRELLA 123 DE DEMO", "PADRE DEMO (FC)", "MADRE DEMO"),
        ("GCR", "LUNA DEMO", "OTRO PADRE", "OTRA MADRE"),
    ]
    assert r[0].propietario == "CRIADERO DEMO" and r[0].criador == "DEMO" and r[1].montador == "ANA DEMO"


def test_parsear_posts_mezcla_formatos_y_fechas_iso():
    df = parsear_posts([{"url": "a", "texto": POST},
                        {"url": "b", "texto": FICHA, "evento": "Publicaciones @demo 2026-11",
                         "fecha": "2026-11-08T01:42:45.000Z"}])
    assert len(df) == 5 and df.fecha_post.notna().all()
    assert str(df.fecha_post.iloc[-1].date()) == "2026-11-08"


def test_post_asociacion_usa_cabecera_y_fecha_del_post():
    texto = ("12 EXPO PRUEBA 2025\nGrado A\n\nGRAN CAMPEONATO YEGUAS\nTrocha Colombiana\n.\n"
             "GC LUNA DE PRUEBA\n(Sol de Ensayo X Estrella Ficticia AM Cometa Inventado)\u2028Propietario: Criadero Uno\n")
    df = parsear_posts([{"url": "u1", "texto": texto, "fecha": "2025-01-26T10:00:00Z", "evento": "Publicaciones @x 2025-01"}])
    assert len(df) == 1
    r = df.iloc[0]
    assert r.evento == "12 EXPO PRUEBA 2025"
    assert str(r.fecha_post.date()) == "2025-01-26"
    assert (r.padre, r.madre, r.abuelo_materno) == ("Sol de Ensayo", "Estrella Ficticia", "Cometa Inventado")


def test_cargar_andares_y_unir_con_posts(tmp_path):
    from horse_ai.ferias import FUENTE_ANDARES, a_formato_base, cargar_andares, unir_andares
    ruta = tmp_path / "andares.csv"
    ruta.write_text(
        "feria|fecha|grado|andar|categoria|puesto|ejemplar|padre|madre|jinete\n"
        "FERIA DEMO 2026|2026-02-28|A|P3|GRAN CAMPEONATO HEMBRAS|GC|ESTRELLA DEL VALLE|TRUENO DEL NORTE (FC)|BRISA DEL SUR|Juan Demo\n"
        "FERIA DEMO 2026|2026-02-28|A|P3|YEGUAS 48-60 MESES|1|ESTRELLA DEL VALLE|TRUENO DEL NORTE (FC)|BRISA DEL SUR|Juan Demo\n"
        "FERIA DEMO 2026|2026-02-28|A|P3|CABALLOS CASTRADOS|2|CAPON DEMO (CAPON)|No Registra|No Registra|Pedro Demo\n"
        "FERIA DEMO 2026|2026-02-28|A|P3|CABALLOS CASTRADOS|2|CAPON DEMO (CAPON)|No Registra|No Registra|Pedro Demo\n")
    da = cargar_andares(ruta)
    assert len(da) == 3  # el duplicado exacto se descarta
    assert set(da.modalidad) == {"trocha"} and set(da.fuente) == {FUENTE_ANDARES}
    capon = da[da.ejemplar.str.startswith("CAPON")].iloc[0]
    assert pd.isna(capon.padre) and pd.isna(capon.madre) and capon.titulo == "2"
    assert da.loc[da.titulo == "GC", "puntos_indicativos"].item() == 10

    posts = parsear_posts([{"url": "u1", "texto": POST}])
    posts["evento"] = "FERIA DEMO 2026"
    unido = unir_andares(posts, da)
    # la trocha de esa feria sale solo de Andares; el paso fino de los posts se conserva
    assert (unido[unido.modalidad == "trocha"].fuente == FUENTE_ANDARES).all()
    assert (unido.modalidad == "paso_fino").sum() == (posts.modalidad == "paso_fino").sum()

    ferias, res = a_formato_base(da)
    assert ferias.grado.item() == "A" and ferias.fuente.item() == FUENTE_ANDARES
    assert res.loc[res.premio == "GC", "observaciones"].item().startswith("padre: TRUENO DEL NORTE (FC)")


def test_andares_quita_sufijo_de_andar_en_el_id(tmp_path):
    from horse_ai.ferias import cargar_andares
    ruta = tmp_path / "a.csv"
    ruta.write_text("feria|fecha|grado|andar|categoria|puesto|ejemplar|padre|madre|jinete\n"
                    "F 2026|2026-01-01|A|P3|POTROS 36-48 MESES|1|HIJO DEMO|Sol Demo P2|Madre Demo P1|X\n")
    r = cargar_andares(ruta).iloc[0]
    assert r.padre == "Sol Demo P2" and r.padre_id == "SOL DEMO" and r.madre_id == "MADRE DEMO"
