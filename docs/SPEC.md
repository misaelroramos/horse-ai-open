# Especificación v0

## Entidades
- **Caballo**: id, nombre, sexo, fecha_nacimiento, criadero, padre_id, madre_id.
- **Evento**: id, fecha, lugar, nivel (local/nacional/internacional), modalidad.
- **Resultado**: caballo_id, evento_id, modalidad, categoria, puntaje, puesto, n_competidores, jinete/entrenador.

Pedigrí = aristas caballo→padre y caballo→madre (hasta 4 generaciones).

## Objetivo (por modalidad, modelos separados)
Y = desempeño ajustado del caballo (puntaje normalizado por evento/categoría, o
probabilidad de top-N). Modalidades: trocha | trote y galope | paso fino.
Sujeto a confirmar con el usuario.

## Features
- Genéticas: media y varianza de la progenie de padre, madre, abuelos (out-of-fold);
  coeficiente de endogamia; ancestros comunes; linajes.
- Controles: edad, sexo, categoría, nivel del evento, entrenador.

## Validación
- Partición por tiempo y por grupo (línea paterna). Sin fuga: las estadísticas del
  ancestro excluyen al propio potro y a su descendencia futura.
- Métricas: RMSE/MAE, Spearman por cohorte, calibración de intervalos.

## Salida
Para (yegua, semental): predicción + intervalo + ancestros que más aportan.
