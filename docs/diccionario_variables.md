# Diccionario de variables

Variables del conjunto de datos tras la limpieza del notebook `01_EDA` y la preparación del notebook `02_preparacion`.

| Variable | Significado | Uso en el modelo |
|---|---|---|
| `PRECIO_USD` | Precio por noche en dólares estadounidenses | Variable objetivo |
| `LOG_PRECIO` | Logaritmo de `PRECIO_USD` | Variable con la que se entrenan los modelos |
| `MAX_HUESPEDES` | Capacidad máxima de huéspedes | Predictora |
| `ESPACIO_ALOJAMIENTO` | Alojamiento entero o habitación | Predictora, codificada como `ESPACIO_ENTERO` (1 entero, 0 habitación) |
| `UBICACION` | Zona del alojamiento (7 zonas) | Predictora, codificada como 6 columnas `ZONA_` (Bayahibe es la referencia) |
| `ES_SUPER_ANFITRION` | El anfitrión tiene el distintivo de superanfitrión (0/1) | Predictora |
| `FLAG_RESERV_INMEDIATA` | Admite reserva inmediata (0/1) | Predictora |
| `FLAG_CANCELAC_GRATUITA` | Ofrece cancelación gratuita (0/1) | Predictora |
| `FLAG_LLEGADA_AUTONOMA` | Permite llegada autónoma (0/1) | Predictora |
| `CANTIDAD_BAÑOS` | Número de baños | Probada en `03_modelado`; no se usa |
| `BANOS_POR_HUESPED` | Baños divididos entre huéspedes (variable creada) | Probada en `03_modelado`; no se usa |
| `TITULO_ALOJAMIENTO` | Título del anuncio | Solo para agrupar en la división (`GRUPO`) |
| `GRUPO` | Título normalizado (minúsculas, sin espacios sobrantes) | Grupo para `train_test_split` y `GroupKFold` |
