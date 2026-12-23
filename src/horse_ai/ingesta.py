"""Ingesta de datos reales: normalización de nombres y construcción del pedigrí.

Problema: el mismo caballo aparece escrito distinto según la fuente ("FARÓN DE PRUEBA", "Faron de Prueba (FC)",
"MAREA DE LAS PRUEBAS(FC)(AVID*000...)"). Si no se unifica, el pedigrí se rompe y la endogamia sale mal.

Reglas de seguridad:
- Solo se unifican nombres cuya clave normalizada es IGUAL.
- Nombres parecidos pero distintos NO se fusionan: se registran como aviso para revisión humana.
  (Fusionar mal dos caballos distintos es peor que dejarlos separados.)
- Los nombres cortos del criador ("Dorado", "Viento Sur") solo se unen al nombre completo mediante una
  tabla de alias explícita, revisada por una persona.
"""
from __future__ import annotations

import difflib
import re
import unicodedata

import pandas as pd


def normalizar_nombre(s: str) -> str:
    """'Farón de Prueba (FC)' -> 'FARON DE PRUEBA'. Quita acentos, paréntesis, puntos y espacios sobrantes."""
    s = unicodedata.normalize("NFKD", str(s))
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = re.sub(r"\([^)]*\)?", " ", s)  # (FC), (AVID*...) incluso sin cerrar
    s = s.replace(".", "")
    s = re.sub(r"[^A-Za-z0-9 ]", " ", s)
    s = re.sub(r"\s+", " ", s).strip().upper()
    s = re.sub(r"^TOTAL ", "", s)
    return re.sub(r" FC$", "", s)  # 'Titan de Valle Demo FC' (sin parentesis, como en redes) = '(FC)'


def _vacio(x) -> bool:
    return x is None or (isinstance(x, float) and pd.isna(x)) or str(x).strip() == ""


def cargar_alias(ruta) -> dict[str, str]:
    """CSV con columnas alias,nombre -> {alias normalizado: nombre normalizado}."""
    t = pd.read_csv(ruta, comment="#")
    return {normalizar_nombre(a): normalizar_nombre(n) for a, n in zip(t.alias, t.nombre)}


HOJAS_CRIADERO = ("Yeguas", "Caballos", "Ventas", "Nacimientos", "Embriones")


def leer_excel_criadero(ruta) -> dict[str, pd.DataFrame]:
    """Lee las hojas tabulares del Excel del criadero (encabezado en la fila 2, columna A vacía).

    Devuelve {hoja: tabla} con columnas en minúscula y sin acentos ('Fecha de Nacimiento' -> 'fecha_nacimiento'),
    sin filas vacías. Las hojas que no existen se omiten.
    """
    xl = pd.ExcelFile(ruta)
    out = {}
    for hoja in HOJAS_CRIADERO:
        if hoja not in xl.sheet_names:
            continue
        t = xl.parse(hoja, header=1)
        t = t.loc[:, [c for c in t.columns if not str(c).startswith("Unnamed")]]
        t.columns = [
            normalizar_nombre(c).lower().replace(" de ", " ").replace(" ", "_") for c in t.columns
        ]
        t = t.dropna(how="all", subset=[c for c in ("nombre", "madre", "padre") if c in t.columns])
        out[hoja] = t.reset_index(drop=True)
    return out


class Pedigri:
    """Registro de caballos con id = nombre normalizado (después de aplicar los alias)."""

    CUTOFF_PARECIDO = 0.90

    def __init__(self, alias: dict[str, str] | None = None):
        self.alias = alias or {}
        self.caballos: dict[str, dict] = {}
        self.avisos: list[tuple[str, str, float]] = []   # (nombre nuevo, parecido existente, similitud)
        self.conflictos: list[str] = []

    def clave(self, nombre: str) -> str:
        k = normalizar_nombre(nombre)
        return self.alias.get(k, k)

    def _id(self, nombre: str, sexo: str | None = None) -> str:
        k = self.clave(nombre)
        if k not in self.caballos:
            parecido = difflib.get_close_matches(k, list(self.caballos), n=1, cutoff=self.CUTOFF_PARECIDO)
            if parecido:
                self.avisos.append((k, parecido[0], round(difflib.SequenceMatcher(None, k, parecido[0]).ratio(), 3)))
            self.caballos[k] = dict(id=k, nombre=str(nombre).strip(), sexo=sexo, registro=None, padre_id=None, madre_id=None)
        elif sexo and not self.caballos[k]["sexo"]:
            self.caballos[k]["sexo"] = sexo
        return k

    def agregar(self, nombre: str, sexo: str | None = None, padre=None, madre=None, registro=None, **extra) -> str:
        i = self._id(nombre, sexo)
        c = self.caballos[i]
        for campo, valor, sx in (("padre_id", padre, "M"), ("madre_id", madre, "F")):
            if _vacio(valor):
                continue
            pid = self._id(valor, sx)
            if c[campo] not in (None, pid):
                self.conflictos.append(f"{i}: {campo} era {c[campo]} y ahora llega {pid} (se conserva el primero)")
            else:
                c[campo] = pid
        if not _vacio(registro) and not c["registro"]:
            c["registro"] = str(registro)
        c.update({k: v for k, v in extra.items() if not _vacio(v)})
        return i

    def a_tabla(self) -> pd.DataFrame:
        return pd.DataFrame(self.caballos.values())

    def para_modelo(self) -> pd.DataFrame:
        """Tabla indexada por id con padre_id y madre_id, lista para coef_endogamia / blup."""
        return self.a_tabla().set_index("id", drop=False)

    def completitud(self, i: str, generaciones: int = 2) -> float:
        """Fracción de ancestros conocidos hasta `generaciones` (2 -> padres + 4 abuelos = 6 casillas)."""
        nivel, conocidos, total = [i], 0, 0
        for _ in range(generaciones):
            sig = []
            for x in nivel:
                c = self.caballos.get(x) if x else None
                for p in ((c["padre_id"], c["madre_id"]) if c else (None, None)):
                    total += 1
                    conocidos += p is not None
                    sig.append(p)
            nivel = sig
        return conocidos / total

    def evidencia_cruce(self, semental: str, yegua: str) -> str:
        """'alta' si ambos tienen padres y abuelos completos, 'media' si ambos tienen al menos los dos padres,
        'baja' en otro caso (una endogamia de 0 con evidencia baja NO significa que no haya parentesco)."""
        a, b = self.completitud(semental), self.completitud(yegua)
        if min(a, b) == 1:
            return "alta"
        if min(self.completitud(semental, 1), self.completitud(yegua, 1)) == 1:
            return "media"
        return "baja"

    def resumen(self) -> dict:
        t = self.a_tabla()
        return dict(
            caballos=len(t),
            con_ambos_padres=int(t.padre_id.notna().__and__(t.madre_id.notna()).sum()),
            sin_padres=int((t.padre_id.isna() & t.madre_id.isna()).sum()),
            avisos_nombres_parecidos=len(self.avisos),
            conflictos=len(self.conflictos),
        )
