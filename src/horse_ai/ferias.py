"""Resultados de ferias equinas publicados como texto (p. ej. los posts de resultados de Fedequinas en Instagram).

Formato típico de un post de resultados:

    XLII EXPOSICIÓN NACIONAL EQUINA
    FEDEQUINAS - CIUDAD 2026
    .
    TROCHA COLOMBIANA
    Gran Campeonato Yeguas
    .
    GC NOMBRE DE LA YEGUA
    (Padre X Madre)
    AM. Abuelo materno
    Propietario: ...
    Montador: ...
    .
    1 OTRA YEGUA
    (Padre X Madre)
    ...

De cada ejemplar se extrae el cruce (padre x madre) y el abuelo materno, que es lo que necesita el pedigrí.
El parser es tolerante: si un bloque no trae paréntesis con el cruce, se ignora (no se inventan padres).
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass

import pandas as pd

from .ingesta import normalizar_nombre

MODALIDADES = {
    "TROCHA COLOMBIANA": "trocha",
    "TROCHA PURA": "trocha",
    "TROCHA Y GALOPE": "trocha_galope",
    "TROTE Y GALOPE": "trote_galope",
    "PASO FINO": "paso_fino",
}

# Título que antecede al nombre del ejemplar
_TITULO = r"(GC[A-Z]{0,3}|CJR|CJ|CR|C|RC|\d{1,2}(?:[º°o.])?)"  # GC, GCR, GCM(R), GCMP...
_RE_ENTRADA = re.compile(rf"^{_TITULO}[\s.\-:]+(.+?)$")
_RE_CRUCE = re.compile(r"\(\s*(.+?)\s+[xX×]\s+(.+?)\s*\)")
_RE_AM = re.compile(r"^A\.?\s?M\.?(?:\s*[:.]\s*|\s+)(.+)$", re.I)  # 'AM. Abuelo' (no 'Amazona:')
_RE_DIA = re.compile(r"^(lunes|martes|mi[eé]rcoles|jueves|viernes|s[aá]bado|domingo)\b", re.I)
_RE_FECHA_POST = re.compile(r"\bel (\w+ \d{1,2}, \d{4})")
_RE_PERSONA = re.compile(r"^(Propietari[oa]s?|Montador(?:a)?|Criadero|Criador(?:a)?|Expositor(?:a)?|Jinete|Amazona|Chal[aá]n|Pasta|Monta)\s*:\s*(.*)$", re.I)
_RE_AM_DENTRO = re.compile(r"\s*/?\s+A\.?\s?M\.?\s+", re.I)  # '(Padre X Madre AM Abuelo)'
_RE_SUBEVENTO = re.compile(r"^Evento(?: Especial)?\s*:\s*(.+)$", re.I)
_RE_GRADO_LINEA = re.compile(r"^Grado\s+(.+)$", re.I)
_NO_REPORTADO = {"NO REPORTADO", "NO REPORTADA", "DESCONOCIDO", "NN", "SIN DATO"}
_SEPARADOR = re.compile(r"^[\s.\u200e\u200f·•\-_*]*$")

PUNTOS_TITULO = {"GC": 10, "GCR": 8, "CJ": 7, "CJR": 5, "C": 6, "CR": 5, "RC": 5, "1": 4, "2": 3, "3": 2, "4": 1, "5": 1}


def es_gran_campeon(titulo: str) -> bool:
    """GC y sus variantes (GCM, GCMP...), sin los reservados (GCR, GCMR)."""
    return isinstance(titulo, str) and titulo.startswith("GC") and not titulo.endswith("R")


def puntos_titulo(titulo: str) -> float:
    if not isinstance(titulo, str):
        return 0.0
    if titulo.startswith("GC") and titulo not in PUNTOS_TITULO:
        return 8.0 if titulo.endswith("R") else 10.0
    return float(PUNTOS_TITULO.get(titulo, 0))


@dataclass
class Resultado:
    evento: str
    fecha_post: str | None
    modalidad: str | None
    categoria: str | None
    titulo: str
    ejemplar: str
    padre: str
    madre: str
    abuelo_materno: str | None = None
    propietario: str | None = None
    montador: str | None = None
    criador: str | None = None
    subevento: str | None = None
    grado: str | None = None
    fuente: str | None = None


def _sin_acentos(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    return "".join(ch for ch in s if not unicodedata.combining(ch)).upper()


def _modalidad(linea: str) -> str | None:
    u = _sin_acentos(linea)
    for k, v in MODALIDADES.items():
        if k in u and len(u) <= len(k) + 25:  # línea de encabezado, no una frase larga
            return v
    return None


def _limpiar_nombre(s: str) -> str:
    s = re.sub(r"[\u200e\u200f]", "", s)
    s = re.sub(r"[\U0001F000-\U0001FFFF\u2600-\u27BF]", "", s)  # emojis
    return re.sub(r"\s+", " ", s).strip(" .-:")


def _titulo_normal(t: str) -> str:
    return re.sub(r"[º°o.]$", "", t.upper())


def _quitar_prefijo_instagram(texto: str) -> tuple[str, str | None]:
    """'1,521 likes, 2 comments - cuenta el February 28, 2026: "TEXTO"' -> ('TEXTO', 'February 28, 2026')."""
    fecha = None
    m = _RE_FECHA_POST.search(texto[:200])
    if m:
        fecha = m.group(1)
        i = texto.find(":", m.end())
        if i != -1:
            texto = texto[i + 1:].strip()
    return texto.strip().strip('"').strip(), fecha


def _separar_cruce(padre: str, madre: str) -> tuple[str | None, str | None, str | None]:
    """Limpia el cruce; si el abuelo materno viene dentro del paréntesis ('Madre AM Abuelo') lo separa.
    'No reportado' queda como desconocido (None)."""
    am = None
    partes = _RE_AM_DENTRO.split(madre, maxsplit=1)
    if len(partes) == 2:
        madre, am = partes
    padre, madre = _limpiar_nombre(padre), _limpiar_nombre(madre)
    am = _limpiar_nombre(am) if am else None
    norm = lambda x: x if x and _sin_acentos(x) not in _NO_REPORTADO else None  # noqa: E731
    return norm(padre), norm(madre), norm(am)


def parsear_post(texto: str, fuente: str | None = None) -> list[Resultado]:
    """Extrae los ejemplares con cruce conocido de un post de resultados."""
    cuerpo, fecha = _quitar_prefijo_instagram(texto)
    lineas = [_limpiar_nombre(l) for l in cuerpo.splitlines()]
    utiles = [l for l in lineas if l and not _SEPARADOR.match(l)]
    if not utiles:
        return []

    # Evento: líneas iniciales hasta la primera modalidad o la primera entrada
    ev = []
    for l in utiles:
        if _RE_ENTRADA.match(l) and not _RE_EVENTO.search(l):  # "41 EXPO NACIONAL" no es un 41.º puesto
            break
        if _modalidad(l) or _RE_CRUCE.search(l) or _RE_DIA.match(l):
            break
        if ev and _RE_CATEGORIA.search(l):
            break  # "GRAN CAMPEONATO YEGUAS", "Caballos de 60 a 78 meses": categoría, no parte del evento
        if _RE_GRADO_SOLO.match(l):
            continue
        ev.append(l)
    evento = " ".join(ev[:3])

    if re.search(r"\b(MULAR|ASNAL)", _sin_acentos(cuerpo)):
        return []  # mulares y asnales no entran al modelo de caballos

    out: list[Resultado] = []
    modalidad = categoria = subevento = grado = None
    actual: Resultado | None = None
    pendiente: tuple[str, str] | None = None  # (titulo, nombre) esperando su cruce

    for l in utiles:
        m_mod = _modalidad(l)
        if m_mod:
            modalidad, categoria, pendiente = m_mod, None, None
            continue

        cruce = _RE_CRUCE.search(l)
        ent = _RE_ENTRADA.match(l[: cruce.start()].strip() if cruce else l)

        if cruce and (ent or pendiente):
            titulo, nombre = (ent.group(1), ent.group(2)) if ent else pendiente
            padre, madre, am = _separar_cruce(cruce.group(1), cruce.group(2))
            pendiente = None
            if not (padre and madre):
                actual = None
                continue
            actual = Resultado(evento=evento, fecha_post=fecha, modalidad=modalidad, categoria=categoria,
                               titulo=_titulo_normal(titulo), ejemplar=_limpiar_nombre(nombre),
                               padre=padre, madre=madre, abuelo_materno=am, subevento=subevento, grado=grado,
                               fuente=fuente)
            out.append(actual)
            continue
        m_sub = _RE_SUBEVENTO.match(l)
        if m_sub:
            subevento, modalidad, categoria, actual = _limpiar_nombre(m_sub.group(1)), None, None, None
            continue
        m_gr = _RE_GRADO_LINEA.match(l)
        if m_gr:
            grado = _limpiar_nombre(m_gr.group(1)) or None
            continue
        if ent and not cruce:
            pendiente = (ent.group(1), ent.group(2))
            actual = None
            continue

        am = _RE_AM.match(l)
        if am and actual:
            actual.abuelo_materno = actual.abuelo_materno or _limpiar_nombre(am.group(1))
            continue
        per = _RE_PERSONA.match(l)
        if per:
            if actual:
                campo = _sin_acentos(per.group(1))
                v = _limpiar_nombre(per.group(2)) or None
                if campo.startswith("PROPIET"):
                    actual.propietario = v
                elif campo.startswith("CRIAD") or campo == "PASTA":
                    actual.criador = v
                else:
                    actual.montador = v
            continue
        if _RE_DIA.match(l) or l.startswith("#") or l.startswith("@"):
            continue
        # Cualquier otra línea corta tras la modalidad es el nombre de la categoría
        if modalidad and len(l) <= 80:
            categoria, actual, pendiente = l, None, None
    return out


_RE_CATEGORIA = re.compile(r"\b(MESES|CAMPEONATO|YEGUAS|CABALLOS|POTRANCAS|POTROS|CASTRADOS)\b", re.I)
_RE_GRADO_SOLO = re.compile(r"^GRADO\s+(AAA|AA|A|B)\b\W*$", re.I)
_RE_EVENTO = re.compile(r"\b(EXPO\w*|FERIA|FUTURO|MUNDIAL|NACIONAL|CONCURSO|EXPOSICI[OÓ]N)\b", re.I)


def _evento_de_cabecera(texto: str) -> str | None:
    """Primeras líneas del post, si nombran una feria (EXPO..., FERIA, MUNDIAL...)."""
    ev = []
    texto, _ = _quitar_prefijo_instagram(texto)
    for l in (_limpiar_nombre(x.replace("*", "")) for x in texto.splitlines()):
        if not l or _SEPARADOR.match(l):
            continue
        if _modalidad(l) or _RE_DIA.match(l) or _RE_CATEGORIA.search(l) or _titulo_de_texto(l) or len(ev) == 2:
            break
        if not _RE_GRADO_SOLO.match(l):
            ev.append(l)
    evento = " ".join(ev)
    return evento if _RE_EVENTO.search(evento) else None


def parsear_posts(posts: list[dict]) -> pd.DataFrame:
    """posts: [{'url':..., 'texto':..., 'fecha'?, 'evento'?}] -> tabla de resultados, sin duplicados.

    'evento' y 'fecha' del post se usan cuando el texto no nombra la feria o no trae fecha
    (posts de asociaciones como @asdesilla)."""
    filas = []
    for p in posts:
        texto = p.get("texto", "")
        rs = parsear_post(texto, p.get("url"))
        if not rs:  # formato ficha (Padre: / Madre:)
            rs = parsear_post_fichas(texto, p.get("url"), p.get("evento"), p.get("fecha"))
        for r in rs:
            if not _RE_EVENTO.search(r.evento or ""):
                r.evento = _evento_de_cabecera(texto) or p.get("evento") or r.evento
            if not r.fecha_post:
                r.fecha_post = p.get("fecha")
        filas += [asdict(r) for r in rs]
    df = pd.DataFrame(filas, columns=list(Resultado.__dataclass_fields__))
    if df.empty:
        return df
    iso = pd.to_datetime(df["fecha_post"], errors="coerce", utc=True, format="ISO8601").dt.tz_localize(None).dt.normalize()
    df["fecha_post"] = pd.to_datetime(df["fecha_post"], format="%B %d, %Y", errors="coerce").fillna(iso)
    for c in ("ejemplar", "padre", "madre", "abuelo_materno"):
        df[c + "_id"] = df[c].map(lambda s: normalizar_nombre(s) if isinstance(s, str) and s else None)
    df["puntos_indicativos"] = df["titulo"].map(puntos_titulo)
    return df.drop_duplicates(subset=["evento", "subevento", "modalidad", "categoria", "titulo", "ejemplar_id"]).reset_index(drop=True)


def resumen_cruces(df: pd.DataFrame, por: tuple[str, ...] = ("padre_id", "madre_id")) -> pd.DataFrame:
    """Cuenta premios por cruce (o por padre, o padre x abuelo materno = 'nick').

    puntos_indicativos es una escala propia (GC=10, GCR=8, C=6, CR=5, 1.º=4 ...), NO el puntaje oficial de Fedequinas.
    Se cuentan ejemplares distintos para no inflar a un solo caballo que gana muchas ferias.
    """
    g = df.groupby(list(por))
    return (pd.DataFrame({
        "ejemplares_distintos": g["ejemplar_id"].nunique(),
        "premios": g.size(),
        "gran_campeonatos": g["titulo"].apply(lambda s: int(s.map(es_gran_campeon).sum())),
        "puntos_indicativos": g["puntos_indicativos"].sum(),
        "ejemplares": g["ejemplar"].apply(lambda s: "; ".join(sorted(set(s)))[:300]),
    }).sort_values(["ejemplares_distintos", "puntos_indicativos"], ascending=False).reset_index())


# ---- Formato de la base DuckDB (scripts/crear_base_datos.py) ----------------------------------------------
ANDAR = {"trocha": "P3", "trote_galope": "P2", "paso_fino": "P1", "trocha_galope": "P4"}
_RE_GRADO = re.compile(r"\bGRADO\s+(AAA|AA|A|B)\b", re.I)


def _slug(s: str) -> str:
    s = _sin_acentos(s or "")
    return re.sub(r"[^A-Z0-9]+", "-", s).strip("-").lower()[:80]


def _ciudad(evento: str) -> str | None:
    """'... FEDEQUINAS - BUCARAMANGA 2026' -> 'Bucaramanga' (lo que sigue al último guion, sin el año)."""
    if not isinstance(evento, str) or " - " not in evento:
        return None
    c = re.sub(r"\b(19|20)\d{2}\b", "", evento.rsplit(" - ", 1)[1]).strip(" .-")
    return c.title() or None


def a_formato_base(df: pd.DataFrame, fuente: str = "instagram @fedequinas.oficial") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convierte la tabla de parsear_posts a (ferias.csv, resultados_ferias.csv).

    - fecha_inicio / fecha_fin: primera y última fecha de publicación de resultados del evento (aproximadas).
    - puesto: número si el título es un puesto (1, 2, 3...); premio: GC, GCR, C, CR...
    - padre, madre y abuelo materno van en observaciones y también en el CSV aparte que devuelve a_cruces().
    - puntos queda vacío: los puntos oficiales de Fedequinas no salen en los posts.
    """
    d = df.copy()
    d["temporada"] = d.fecha_post.dt.year.astype("Int64")
    d["feria_id"] = [_slug(e) if pd.isna(t) or _slug(e).endswith(str(t)) else f"{_slug(e)}-{t}"
                     for e, t in zip(d.evento, d.temporada)]
    g = d.groupby("feria_id")
    ferias = pd.DataFrame({
        "nombre": g.evento.first(),
        "ciudad": g.evento.first().map(_ciudad), "departamento": None,
        "fecha_inicio": g.fecha_post.min().dt.strftime("%Y-%m-%d"),
        "fecha_fin": g.fecha_post.max().dt.strftime("%Y-%m-%d"),
        "grado": g.grado.first().fillna(
            g.evento.first().map(lambda e: (m.group(1).upper() if (m := _RE_GRADO.search(e or "")) else None))),
        "temporada": g.temporada.first(),
        "fuente": g.fuente.apply(lambda s: FUENTE_ANDARES if (s == FUENTE_ANDARES).all() else f"{fuente}; {len(set(s))} posts"),
    }).reset_index()
    es_num = d.titulo.str.fullmatch(r"\d+")
    res = pd.DataFrame({
        "feria_id": d.feria_id,
        "ejemplar": d.ejemplar,
        "andar": d.modalidad.map(ANDAR),
        "categoria": [" - ".join(x for x in (s, c) if isinstance(x, str) and x) or None
                      for s, c in zip(d.subevento, d.categoria)],
        "puesto": d.titulo.where(es_num),
        "premio": d.titulo.where(~es_num),
        "puntos": None,
        "criadero": d.criador,
        "propietario": d.propietario,
        "jinete": d.montador,
        "juez": None,
        "fuente": d.fuente,
        "observaciones": [f"padre: {p} | madre: {m}" + (f" | abuelo materno: {a}" if isinstance(a, str) and a else "")
                          for p, m, a in zip(d.padre, d.madre, d.abuelo_materno)],
    })
    return ferias, res


def a_cruces(df: pd.DataFrame) -> pd.DataFrame:
    """CSV aparte con el cruce de cada ejemplar premiado (uno por ejemplar)."""
    c = df.sort_values("fecha_post").drop_duplicates("ejemplar_id", keep="last")
    return c[["ejemplar", "padre", "madre", "abuelo_materno", "ejemplar_id", "padre_id", "madre_id",
              "abuelo_materno_id"]].assign(andar=c.modalidad.map(ANDAR), fuente=c.fuente).reset_index(drop=True)


# ---- Formato "ficha": Padre: / Madre: en líneas separadas (posts de asociaciones como Asdesilla) ------------
_RE_PADRE_LINEA = re.compile(r"^Padre\s*:\s*(.+)$", re.I)
_RE_MADRE_LINEA = re.compile(r"^Madre\s*:\s*(.+)$", re.I)
_TITULOS_TEXTO = [  # (patrón sobre el texto sin acentos, título corto); el primero que calce gana
    (r"GRAN CAMPEON(A)? .*RESERVAD|GRAN CAMPEON(A)? RESERVAD", "GCR"),
    (r"GRAN CAMPEON(A)? JOVEN", "GC"),
    (r"GRAN CAMPEON", "GC"),
    (r"SUBCAMPEON(A)? JOVEN|CAMPEON(A)? JOVEN RESERVAD", "CJR"),
    (r"CAMPEON(A)? JOVEN", "CJ"),
    (r"CAMPEON(A)? RESERVAD|SUBCAMPEON", "CR"),
    (r"CAMPEON", "C"),
    (r"PRIMER (PUESTO|LUGAR)|\b1(ER|O)? PUESTO", "1"),
    (r"SEGUNDO (PUESTO|LUGAR)|\b2(DO|O)? PUESTO", "2"),
    (r"TERCER(O)? (PUESTO|LUGAR)|\b3(ER|O)? PUESTO", "3"),
    (r"CUARTO (PUESTO|LUGAR)", "4"),
    (r"QUINTO (PUESTO|LUGAR)", "5"),
    (r"PRIMER FINALISTA", "6"),
    (r"SEGUNDO FINALISTA", "7"),
]


def _titulo_de_texto(linea: str) -> str | None:
    u = _sin_acentos(linea)
    for pat, t in _TITULOS_TEXTO:
        if re.search(pat, u):
            return t
    return None


def parsear_post_fichas(texto: str, fuente: str | None = None, evento: str | None = None,
                        fecha: str | None = None) -> list[Resultado]:
    """Posts con bloques:  **TÍTULO** / **NOMBRE** / Padre: X / Madre: Y / Propietario / Criadero / Montador."""
    lineas = [_limpiar_nombre(l.replace("*", "")) for l in texto.splitlines()]
    lineas = [l for l in lineas if l and not _SEPARADOR.match(l)]
    if re.search(r"\b(MULAR|ASNAL)", _sin_acentos(texto)):
        return []
    out: list[Resultado] = []
    modalidad = categoria = None
    actual: Resultado | None = None
    for i, l in enumerate(lineas):
        m_mod = _modalidad(l)
        if m_mod and not _RE_PADRE_LINEA.match(l) and not _RE_MADRE_LINEA.match(l):
            modalidad = m_mod
            continue
        mp = _RE_PADRE_LINEA.match(l)
        if mp:
            mm = _RE_MADRE_LINEA.match(lineas[i + 1]) if i + 1 < len(lineas) else None
            j = i - 1  # nombre del ejemplar: línea anterior que no es persona ni título
            nombre = lineas[j] if j >= 0 else None
            titulo = _titulo_de_texto(lineas[j - 1]) if j >= 1 else None
            padre, madre, am = _separar_cruce(mp.group(1), mm.group(1) if mm else "")
            if not (nombre and padre and madre) or _RE_PERSONA.match(nombre):
                actual = None
                continue
            actual = Resultado(evento=evento or "", fecha_post=fecha, modalidad=modalidad, categoria=categoria,
                               titulo=titulo or "?", ejemplar=re.sub(r"\s*\(.*$", "", nombre).strip(),
                               padre=padre, madre=re.sub(r"\s*\(.*$", "", madre).strip(), abuelo_materno=am,
                               fuente=fuente)
            out.append(actual)
            continue
        if _RE_MADRE_LINEA.match(l):
            continue
        am = _RE_AM.match(l) or re.match(r"^Abuelo\s+materno\s*:\s*(.+)$", l, re.I)
        if am and actual:
            actual.abuelo_materno = actual.abuelo_materno or _limpiar_nombre(am.group(1))
            continue
        per = _RE_PERSONA.match(l)
        if per and actual:
            campo, v = _sin_acentos(per.group(1)), (_limpiar_nombre(per.group(2)) or None)
            if campo.startswith("PROPIET"):
                actual.propietario = v
            elif campo.startswith("CRIAD") or campo == "PASTA":
                actual.criador = v
            else:
                actual.montador = re.sub(r"\s*\(.*$", "", v or "") or None
    return out


# ---- Exportación de la app Andares (premios por feria con padre, madre y jinete) --------------------------
FUENTE_ANDARES = "app Andares"
_ANDAR_A_MODALIDAD = {v: k for k, v in ANDAR.items()}
_SIN_DATO_ANDARES = {"NO REGISTRA", ""}
_RE_SUFIJO_ANDAR = re.compile(r"\s+P[1-4]\s*$", re.I)


def cargar_andares(ruta) -> pd.DataFrame:
    """Lee el CSV transcrito de Andares (separado por '|': feria|fecha|grado|andar|categoria|puesto|ejemplar|padre|madre|jinete)
    y lo deja con las mismas columnas que parsear_posts, para unirlo a los resultados de Instagram.

    puesto trae el premio tal como lo muestra la app: GC, GCR, C (campeón de la categoría) o 1..5.
    'No Registra' en padre o madre se deja vacío (no se inventa el cruce)."""
    t = pd.read_csv(ruta, sep="|", dtype=str, keep_default_na=False)
    vacio = lambda s: s.where(~s.str.strip().str.upper().isin(_SIN_DATO_ANDARES), None)
    df = pd.DataFrame({
        "evento": t.feria.str.strip(),
        "fecha_post": pd.to_datetime(t.fecha, errors="coerce"),
        "modalidad": t.andar.map(_ANDAR_A_MODALIDAD),
        "categoria": t.categoria.str.strip().str.capitalize(),
        "titulo": t.puesto.str.strip().str.upper(),
        "ejemplar": t.ejemplar.str.strip(),
        "padre": vacio(t.padre),
        "madre": vacio(t.madre),
        "abuelo_materno": None,
        "propietario": None,
        "montador": vacio(t.jinete),
        "criador": None,
        "subevento": None,
        "grado": t.grado.str.strip().replace("", None),
        "fuente": FUENTE_ANDARES,
    })
    # Andares agrega el andar de registro al nombre ("Viento Sur De Finca Demo P2"); para el id se quita,
    # así el mismo caballo no queda partido en dos frente a los posts que lo escriben sin sufijo.
    for c in ("ejemplar", "padre", "madre", "abuelo_materno"):
        df[c + "_id"] = df[c].map(lambda s: normalizar_nombre(_RE_SUFIJO_ANDAR.sub("", s)) if isinstance(s, str) and s else None)
    df["puntos_indicativos"] = df["titulo"].map(puntos_titulo)
    return df.drop_duplicates(subset=["evento", "modalidad", "categoria", "titulo", "ejemplar_id"]).reset_index(drop=True)


def unir_andares(df_posts: pd.DataFrame, df_andares: pd.DataFrame) -> pd.DataFrame:
    """Une ambas fuentes. Si una feria está en Andares, sus premios de ese andar salen de Andares
    (lista completa por categoría) y se descartan los de los posts para no contarlos dos veces."""
    if df_andares.empty:
        return df_posts
    cubiertas = set(zip(df_andares.evento, df_andares.modalidad))
    dup = [(e, m) in cubiertas for e, m in zip(df_posts.evento, df_posts.modalidad)]
    return pd.concat([df_posts[~pd.Series(dup, index=df_posts.index)], df_andares], ignore_index=True)
