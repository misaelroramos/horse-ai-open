-- Sementales según los premios de sus crías en las 74 ferias de 2025 y 2026 (criadero.duckdb).
-- Título: gran campeón, campeón o campeón joven, y sus reservados. Solo sementales con 10 o más crías premiadas.
WITH premios AS (
    SELECT r.ejemplar_id, r.premio,
           -- 'TYFOIN' es una errata de la fuente
           CASE WHEN p.padre_id LIKE 'TYFOIN DE SANTA ISABEL%' THEN 'TYFON DE SANTA ISABEL' ELSE p.padre_id END AS padre_id
    FROM resultados_ferias r
    JOIN pedigri p ON p.id = r.ejemplar_id
    WHERE p.padre_id IS NOT NULL
)
SELECT pa.nombre AS semental,
       count(DISTINCT pr.ejemplar_id) AS crias_premiadas,
       count(DISTINCT pr.ejemplar_id) FILTER (
           pr.premio IN ('GC','GCR','C','CR','CJ','CJR','GCM','GCRM','GCMR','GCMP')) AS crias_con_titulo,
       round(100.0 * crias_con_titulo / crias_premiadas, 1) AS pct_con_titulo
FROM premios pr
JOIN ejemplares pa ON pa.id = pr.padre_id
GROUP BY pa.id, pa.nombre
HAVING crias_premiadas >= 10
ORDER BY pct_con_titulo DESC;
