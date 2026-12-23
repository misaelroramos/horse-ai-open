-- Esquema de la base local del criadero (DuckDB).
-- La base se reconstruye completa desde los CSV con scripts/crear_base_datos.py:
-- los CSV son la fuente de verdad y el archivo .duckdb es un derivado (no va a git).

-- Un caballo por fila. id = nombre normalizado (sin acentos, sin "(FC)", en mayúsculas).
CREATE TABLE ejemplares (
    id               VARCHAR PRIMARY KEY,
    nombre           VARCHAR NOT NULL,          -- nombre tal como se ve en la fuente
    sexo             VARCHAR CHECK (sexo IN ('M', 'F')),
    registro         VARCHAR,                   -- registro Fedequinas, si se conoce
    andar            VARCHAR,                   -- P1 paso fino, P2 trote y galope, P3 trocha pura, ...
    criadero         VARCHAR,
    fecha_nacimiento DATE,
    hoja_origen      VARCHAR,                   -- hoja del Excel del criadero de donde salió
    puntos           DOUBLE,                    -- puntos como reproductor (Fedequinas)
    hijos            INTEGER,                   -- hijos evaluados (Fedequinas)
    completitud_2gen DOUBLE                     -- 0 a 1: cuánto del pedigrí a 2 generaciones se conoce
);

-- Padre y madre de cada ejemplar (NULL = no se conoce).
CREATE TABLE pedigri (
    id       VARCHAR PRIMARY KEY REFERENCES ejemplares (id),
    padre_id VARCHAR REFERENCES ejemplares (id),
    madre_id VARCHAR REFERENCES ejemplares (id)
);

-- Ferias equinas: una fila por feria.
CREATE TABLE ferias (
    feria_id     VARCHAR PRIMARY KEY,           -- clave corta, p. ej. 2025-feria-de-las-flores-medellin
    nombre       VARCHAR NOT NULL,
    ciudad       VARCHAR,
    departamento VARCHAR,
    fecha_inicio DATE,
    fecha_fin    DATE,
    grado        VARCHAR,                       -- grado o categoría de la feria (A, B, nacional, ...)
    temporada    INTEGER,                       -- año de la temporada
    fuente       VARCHAR                        -- de dónde salió el dato (URL, boletín, foto del catálogo)
);

-- Resultados por feria: una fila por ejemplar premiado o calificado en una categoría.
CREATE SEQUENCE seq_resultado START 1;
CREATE TABLE resultados_ferias (
    resultado_id    INTEGER PRIMARY KEY DEFAULT nextval('seq_resultado'),
    feria_id        VARCHAR NOT NULL REFERENCES ferias (feria_id),
    ejemplar_nombre VARCHAR NOT NULL,           -- como aparece en la fuente
    ejemplar_id     VARCHAR,                    -- id en ejemplares si se reconoce; NULL si no está en el pedigrí
    andar           VARCHAR,
    categoria       VARCHAR,                    -- p. ej. "Potrancas 36 a 42 meses"
    puesto          INTEGER,
    premio          VARCHAR,                    -- Campeón, Reservado de campeón, Primer puesto, ...
    puntos          DOUBLE,
    criadero        VARCHAR,
    propietario     VARCHAR,
    jinete          VARCHAR,
    juez            VARCHAR,
    fuente          VARCHAR,
    observaciones   VARCHAR
);

-- Ranking anual de Fedequinas (corte a una fecha).
CREATE TABLE ranking_fedequinas (
    fecha_corte     DATE NOT NULL,
    andar           VARCHAR,
    categoria       VARCHAR NOT NULL,
    puesto          INTEGER,
    ejemplar_nombre VARCHAR NOT NULL,
    ejemplar_id     VARCHAR,
    puntos          DOUBLE
);

-- Cruces: candidatos (todavía no hechos), nacimientos y embriones.
CREATE SEQUENCE seq_cruce START 1;
CREATE TABLE cruces (
    cruce_id         INTEGER PRIMARY KEY DEFAULT nextval('seq_cruce'),
    tipo             VARCHAR NOT NULL CHECK (tipo IN ('candidato', 'nacimiento', 'embrion')),
    padre_id         VARCHAR NOT NULL REFERENCES ejemplares (id),
    madre_id         VARCHAR NOT NULL REFERENCES ejemplares (id),
    fecha            DATE,                      -- nacimiento o transferencia; NULL en candidatos
    sexo_cria        VARCHAR,
    andar_madre      VARCHAR,
    endogamia_minima DOUBLE,                    -- MÍNIMO: el pedigrí es corto
    evidencia        VARCHAR                    -- baja / media / alta; con "baja", 0 significa "no se sabe"
);

-- Vistas para mirar la base sin escribir JOINs.
CREATE VIEW v_pedigri AS
SELECT e.nombre, e.sexo, e.andar, e.criadero, e.fecha_nacimiento,
       pa.nombre AS padre, ma.nombre AS madre, e.completitud_2gen
FROM ejemplares e
JOIN pedigri p ON p.id = e.id
LEFT JOIN ejemplares pa ON pa.id = p.padre_id
LEFT JOIN ejemplares ma ON ma.id = p.madre_id;

CREATE VIEW v_yeguas_santa_isabel AS
SELECT nombre, andar, fecha_nacimiento, padre, madre, completitud_2gen
FROM v_pedigri
WHERE criadero = 'Santa Isabel' AND sexo = 'F';

CREATE VIEW v_cruces AS
SELECT c.cruce_id, c.tipo, pa.nombre AS padre, ma.nombre AS madre, c.fecha, c.sexo_cria,
       c.andar_madre, c.endogamia_minima, c.evidencia
FROM cruces c
JOIN ejemplares pa ON pa.id = c.padre_id
JOIN ejemplares ma ON ma.id = c.madre_id;

CREATE VIEW v_resultados AS
SELECT f.temporada, f.fecha_inicio, f.nombre AS feria, f.ciudad, r.categoria, r.puesto, r.premio,
       r.ejemplar_nombre, e.nombre AS ejemplar_en_pedigri, r.andar, r.puntos, r.criadero
FROM resultados_ferias r
JOIN ferias f ON f.feria_id = r.feria_id
LEFT JOIN ejemplares e ON e.id = r.ejemplar_id;
