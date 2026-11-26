# Predicción del precio por noche de alojamientos Airbnb en República Dominicana

Proyecto de Aprendizaje Automático · CUNEF Universidad · Entrega 1 (formulación del problema y EDA)

**Repositorio:** https://github.com/danygs222/ML-Project-1

## Autores

| Nombre completo | Correo CUNEF |
|---|---|
| Dany Gómez Segura | dany.gomez@cunef.edu |
| Mariam Verónica Solano Padilla | mariam.solano@cunef.edu |
| Mailyn María Jirón Arias | mailyn.jiron@cunef.edu |
| Alejandro Francisco Espí Pérez | alejandro.espi@cunef.edu |

---
## 1. Problema de negocio

República Dominicana es uno de los destinos turísticos más importantes del Caribe y bate récords de visitantes año tras año (TODO: cifra de 2025 con enlace a la fuente oficial, la misma que en `00_carga_y_tipos`). Una parte creciente de esa demanda se aloja fuera del circuito hotelero, en viviendas de alquiler turístico publicadas en plataformas como Airbnb.

Muchos de esos anuncios los gestionan particulares o pequeños anfitriones, sin equipos de *revenue management*. Para ellos, fijar el precio por noche es una de las decisiones con más impacto:

- Si el precio es demasiado alto, pierden reservas frente a alojamientos comparables.
- Si es demasiado bajo, dejan ingresos sin cobrar.

**Pregunta que queremos responder:** ¿qué precio por noche es coherente con el mercado para un alojamiento con unas características dadas (tipo, zona, capacidad, habitaciones, baños y condiciones de reserva)?
---
### Carencias de las soluciones actuales

- **Fijar el precio a mano** comparando anuncios parecidos es lento, subjetivo y difícil de hacer bien cuando el mercado tiene miles de anuncios.
- **Las herramientas de precios de la propia plataforma** son opacas: el anfitrión no sabe qué variables pesan ni por qué se le sugiere un precio.
- **Las herramientas comerciales de precios dinámicos** son de pago y están pensadas sobre todo para gestores profesionales con muchos anuncios.

Un modelo explicable entrenado con datos del mercado dominicano permitiría a un anfitrión pequeño obtener un precio de referencia y entender qué características lo justifican.

---

## 2. Datos

### Origen

- **Nombre:** Airbnb Places in Dominican Republic
- **Autor:** Juan Manuel Grullón Jiménez
- **Publicado en:** Mendeley Data, junio de 2024 (versión 1)
- **Enlace:** https://data.mendeley.com/datasets/vpvbx5hypr/1
- **DOI:** 10.17632/vpvbx5hypr.1
- **Fichero usado:** `data/raw/Hospedajes_RD-CLEANED.csv` (5.038 anuncios, 23 columnas, codificación cp1252)

El autor publica dos versiones: `Hospedajes_RD-CLEANED`, que es el dataset original limpio, y `Hospedajes_RD-RAW`, con los valores ausentes rellenados mediante KNN. Usamos la versión `CLEANED` para hacer nosotros el tratamiento de ausentes y poder justificarlo.

## Enfoque elegido

**Tipo de problema.** Aprendizaje supervisado de **regresión**: queremos predecir un número (el precio por noche en USD) a partir de las características del anuncio.

**Variable objetivo (target).** `PRECIO_USD`. Como su distribución es muy asimétrica (pocos anuncios muy caros), el modelo trabajará con el **logaritmo del precio** y la predicción se volverá a pasar a dólares al final.


### Ventajas

- Cubre las principales zonas turísticas del país (Santo Domingo, Punta Cana, Puerto Plata, La Romana, Samaná, Juan Dolio, Bayahibe…).
- Incluye el precio por noche y las características que un anfitrión conoce al publicar: tipo, espacio, capacidad, habitaciones, camas, baños y condiciones de reserva.
- Tamaño manejable (5.038 filas) y fuente académica con DOI, lo que facilita citarla y reproducir el trabajo.

### Desventajas

- **Foto fija:** los datos se recogieron en un único momento, así que no captan la estacionalidad ni la evolución de precios.
- **Ausentes disfrazados:** los valores que faltan aparecen como el texto `"No encontrado"`, no como celdas vacías. Más de la mitad de los anuncios no tienen valoraciones.
- **Errores de captura:** el identificador `ID_ALOJAMIENTO` se guardó en notación científica y perdió dígitos; hay filas duplicadas y valores imposibles (precios 0, alojamientos con 0 baños o habitaciones).
- **Zonas desequilibradas:** Puerto Plata y Santo Domingo concentran la mayoría de los anuncios; algunas zonas tienen menos de 20.
- **Sin ubicación exacta ni servicios:** no hay coordenadas ni información sobre piscina, vistas, etc., que influyen mucho en el precio.
- **Nombres confusos:** pese a su nombre, `RAW` es la versión con imputación y `CLEANED` la original.

---