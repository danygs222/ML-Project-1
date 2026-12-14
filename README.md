# Predicción del precio por noche de alojamientos Airbnb en República Dominicana

Proyecto de Aprendizaje Automático · CUNEF Universidad · Entrega final

**Repositorio:** https://github.com/danygs222/ML-Project-1

## Autores

| Nombre completo | Correo CUNEF |
|---|---|
| Dany Gómez Segura | dany.gomez@cunef.edu |
| Mariam Verónica Solano Padilla | mariam.solano@cunef.edu |
| Mailyn María Jirón Arias | mailyn.jiron@cunef.edu |
| Alejandro Francisco Espí Pérez | alejandro.espi@cunef.edu |

---
## 1. Descripción del problema de negocio
---

Según la Presidencia de la República Dominicana (2026), en 2025 el país recibió 11.676.901 visitantes, un récord histórico. El crecimiento de la actividad turística ha favorecido el desarrollo de diferentes alternativas de alojamiento, entre ellas las viviendas de alquiler turístico publicadas en plataformas como Airbnb.

Para los propietarios y pequeños anfitriones, establecer un precio adecuado por noche es una decisión importante. Un precio demasiado elevado puede reducir la competitividad del alojamiento frente a otras opciones similares, mientras que uno demasiado bajo puede suponer una pérdida de ingresos.

Actualmente, muchos de estos anuncios fijan su precio mediante comparaciones manuales con otros anuncios o con herramientas de recomendación de precios. Sin embargo, estas alternativas pueden resultar subjetivas, poco transparentes o tener un coste adicional.

Por ello, proponemos desarrollar un modelo de Aprendizaje Automático que estime un precio de referencia por noche a partir de las características de cada alojamiento y de las condiciones del mercado turístico dominicano.

**Pregunta de negocio:**

¿Qué precio por noche puede tomar como referencia un anfitrión en República Dominicana según la zona, el tipo de espacio, la capacidad y las condiciones de reserva de su alojamiento?

El objetivo es ofrecer una estimación que sirva de referencia a los anfitriones para tomar decisiones de fijación de precios.

---
### Carencias de las soluciones actuales

* **Fijación del precio a mano:** comparar anuncios parecidos es lento, subjetivo y difícil de hacer bien cuando el mercado tiene miles de anuncios. De acuerdo con Vanian (2015), la propia Airbnb reconoció que ajustar los precios a mano suponía demasiado trabajo para sus anfitriones.
* **Herramientas de recomendación de las plataformas:** las sugerencias no siempre permiten conocer qué variables influyen en el precio ni cómo se calcula la recomendación. Además, según Foroughifar y Mehta (2026), su adopción es baja porque los anfitriones desconfían de su rendimiento.
* **Herramientas comerciales de precios dinámicos:** son de pago (PriceLabs, s. f.) y están pensadas sobre todo para gestores profesionales con muchos anuncios.

Un modelo explicable entrenado con datos del mercado dominicano permitiría a un anfitrión pequeño obtener una referencia de precio basada en las características de su alojamiento.

---
## 2. Origen y descripción de los datos
---

Utilizamos el conjunto de datos *Airbnb Places in Dominican Republic*, publicado por Grullón Jiménez y Mariano (2024) en Mendeley Data.

* **Autores:** Juan Manuel Grullón Jiménez y Deyslen Mariano.
* **Publicado en:** Mendeley Data, junio de 2024, versión 1.
* **Enlace:** https://data.mendeley.com/datasets/vpvbx5hypr/1
* **DOI:** 10.17632/vpvbx5hypr.1
* **Archivo utilizado:** `Hospedajes_RD-CLEANED.csv` (CSV, codificación cp1252).

El conjunto de datos contiene anuncios de alojamientos turísticos en República Dominicana, con el tipo de alojamiento, la ubicación, la capacidad máxima de huéspedes, las habitaciones, las camas, los baños, las condiciones de reserva y el precio por noche.

Los autores publican dos versiones: `Hospedajes_RD-CLEANED` y `Hospedajes_RD-RAW`, esta última con los valores ausentes rellenados mediante KNN. Usamos la versión `CLEANED` para hacer nosotros el tratamiento de ausentes y justificar cada decisión, sin partir de valores ya imputados.

### Ventajas del conjunto de datos

* Incluye alojamientos de las principales zonas turísticas del país.
* Contiene el precio y características relevantes para estimarlo.
* Tiene un tamaño adecuado para el análisis exploratorio y el modelado.
* Procede de una fuente académica con DOI, lo que facilita su identificación y consulta.

### Desventajas

* **Una sola recogida:** no permite analizar la evolución de los precios ni la estacionalidad.
* **Valores ausentes codificados como texto:** algunos aparecen como "No encontrado" en lugar de celdas vacías.
* **Problemas de calidad:** registros duplicados, identificadores dañados y valores erróneos o inconsistentes.
* **Distribución geográfica desigual:** algunas zonas concentran muchos más anuncios que otras.
* **Información limitada:** no hay coordenadas ni servicios del alojamiento (piscina, vistas, cercanía a la playa), que también pueden influir en el precio.

---
## 3. Planteamiento en términos de Aprendizaje Automático
---

Es un problema de **aprendizaje supervisado de regresión**: predecimos una variable numérica continua, el precio por noche en dólares estadounidenses (`PRECIO_USD`).

**Variable objetivo.** El precio es muy asimétrico hacia la derecha, así que los modelos se entrenan sobre su logaritmo (`LOG_PRECIO`) y las predicciones se devuelven a dólares con la exponencial. En el notebook 03 comprobamos que el logaritmo da mejor resultado que el precio sin transformar en los dos modelos.

**Variables predictoras del modelo final:**

* Capacidad: `MAX_HUESPEDES`.
* Tipo de espacio: `ESPACIO_ENTERO` (0 si es habitación, 1 si es alojamiento entero).
* Zona: una columna 0/1 por zona (ZONA_...), con dummy encoding: Bayahibe es la referencia y no tiene columna propia.
* Condiciones del anuncio: `ES_SUPER_ANFITRION`, `FLAG_RESERV_INMEDIATA`, `FLAG_CANCELAC_GRATUITA` y `FLAG_LLEGADA_AUTONOMA`.

**Selección de variables.** En el EDA descartamos las 8 variables de valoraciones y reseñas, porque no existen cuando se publica el anuncio (fuga de información); las habitaciones y las camas, porque aportan casi lo mismo que la capacidad (correlación de 0,88 y 0,90 con `MAX_HUESPEDES`); el tipo de alojamiento, porque sus categorías tienen precios parecidos y la diferencia entre habitación y alojamiento entero ya la recoge el tipo de espacio; y la aceptación de mascotas, porque no separa precios. En el notebook 03 probamos además `CANTIDAD_BAÑOS` y una variable creada por nosotros, `BANOS_POR_HUESPED`: ninguna mejoró el MAE, así que no forman parte del modelo final.

**Métricas.**

* **MAE en dólares (principal):** cuánto se equivoca el modelo de media, en USD por noche. Es fácil de interpretar para un anfitrión y, al ser una media, penaliza los errores grandes en los alojamientos caros.
* **Mediana del error porcentual (complementaria):** el error en proporción al precio en un anuncio típico. Usamos la mediana porque la media del error porcentual se dispara con los alojamientos muy baratos.

---
## 4. Proceso y resultados
---

Cada etapa está en un notebook, que se ejecuta en orden.

| Notebook | Contenido |
|---|---|
| `01_EDA` | Análisis exploratorio, limpieza y decisiones. |
| `02_preparacion` | División en entrenamiento y prueba, imputación, transformaciones y nueva variable. |
| `03_modelado` | Modelo base y modelos candidatos con validación cruzada. |
| `04_hiperparametros` | Ajuste de hiperparámetros del árbol de decisión. |
| `05_evaluacion_final` | Entrenamiento final, evaluación en la prueba, análisis de errores e interpretación. |

### 4.1. Análisis exploratorio (`01_EDA`)

El dataset original tiene 5.038 registros y 23 columnas. Tras la limpieza (duplicados, valores erróneos, ausentes y columnas sin uso) quedan 4.829 anuncios y 14 columnas. Las 14 ubicaciones originales se agrupan en 7 zonas.

Principales conclusiones:

* **La ubicación** es la variable que más separa los precios: la mediana va de 55 USD en Samaná a 850 USD en La Romana.
* **La capacidad:** el precio sube con el número de huéspedes, de 49 USD en alojamientos para 2 a 644,5 USD en los de 11 a 16. A partir de 7 huéspedes también sube el precio por persona.
* **El tipo de espacio:** un alojamiento entero tiene una mediana de 99 USD, frente a 58 USD de una habitación.
* **Las condiciones de reserva y el distintivo de superanfitrión** se asocian a diferencias menores, de 8 a 30 USD en la mediana.
* **El tipo de alojamiento y aceptar mascotas** apenas separan precios, y las etiquetas que ponen los anfitriones no siempre son fiables.
* **Títulos repetidos:** 388 de los 4.829 anuncios comparten título con otro. Para que el mismo alojamiento no aparezca a la vez en entrenamiento y prueba, la división se hace por título.

### 4.2. Preparación (`02_preparacion`)

* **División:** separamos los títulos (no los anuncios) en 80 % entrenamiento y 20 % prueba con `train_test_split`. Resultado: 3.862 anuncios de entrenamiento y 967 de prueba, sin ningún título compartido. La prueba no se usa hasta el notebook 05.
* **Imputación con medianas del entrenamiento:** `MAX_HUESPEDES` según el tipo de espacio y `CANTIDAD_BAÑOS` según la capacidad. Las mismas medianas se aplican a la prueba.
* **Transformaciones:** logaritmo del precio y variables 0/1 para el tipo de espacio y la zona.
* **Nueva variable:** `BANOS_POR_HUESPED`, para medir la holgura del alojamiento.

### 4.3. Modelo base y candidatos (`03_modelado`)

Todos los modelos se evalúan con validación cruzada de 5 particiones sobre el entrenamiento (`GroupKFold`, agrupando por título).

| Modelo | MAE (USD) | Mediana del error |
|---|---|---|
| Modelo base: mediana por zona y tipo de espacio | 140,0 | 45,4 % |
| Regresión lineal (log) | 108,3 | 34,7 % |
| Regresión lineal (precio sin transformar) | 160,7 | 82,8 % |
| Árbol de decisión por defecto (log) | 108,1 | 33,2 % |
| Árbol de decisión por defecto (precio sin transformar) | 117,5 | 35,8 % |

Decisiones: entrenar sobre el logaritmo, no usar las variables de baños y llevar el árbol al ajuste de hiperparámetros, porque sobreajusta (71,9 USD de MAE en entrenamiento frente a 108,1 en validación, con 760 hojas). En cada partición, los modelos se entrenan con el 80 % de los títulos y se evalúan con el 20 % restante; el modelo base calcula sus medianas solo con la parte de entrenamiento.

### 4.4. Hiperparámetros (`04_hiperparametros`)

Ajustamos max_depth (3, 4, 5, 6, 8, 10, 12 y sin límite) y min_samples_leaf (1, 5, 10, 20 y 50) con GridSearchCV, la misma validación cruzada agrupada por título y el MAE como criterio. La mejor combinación es `max_depth=None` y `min_samples_leaf=10`: el MAE en validación baja de 108,1 a **97,8 USD** (mediana del error 32,5 %), mejor que la regresión lineal (108,3 USD). El árbol final tiene 14 niveles y 206 hojas.

### 4.5. Evaluación final (`05_evaluacion_final`)

Entrenamos el modelo elegido con todo el conjunto de entrenamiento (3.862 anuncios) y lo evaluamos una sola vez en la prueba (967 anuncios), que no se había usado en ninguna decisión:

| Modelo | MAE (USD) | Mediana del error |
|---|---|---|
| **Árbol de decisión final (log)** | **122,4** | **33,6 %** |
| Regresión lineal (log) | 133,7 | 35,8 % |
| Modelo base | 170,2 | 48,8 % |

El árbol mantiene el mejor resultado. El MAE sube respecto a la validación (97,8 USD) porque la prueba tiene más anuncios de La Romana, la zona más cara (8,1 % frente a 5,8 % en entrenamiento). La mediana del error apenas cambia (33,6 % frente a 32,5 %).

Error en la prueba por tramo de precio:

| Precio real | Anuncios | MAE (USD) | Mediana del error |
|---|---|---|---|
| Hasta 50 USD | 214 | 25,0 | 57,3 % |
| 50-100 USD | 315 | 27,5 | 24,6 % |
| 100-200 USD | 200 | 59,4 | 30,6 % |
| 200-500 USD | 150 | 131,1 | 37,5 % |
| Más de 500 USD | 88 | 827,5 | 49,8 % |

Las variables que más usa el árbol son la capacidad (`MAX_HUESPEDES`) y la zona, sobre todo La Romana y Santo Domingo.

---
## 5. Conclusiones
---

* **Respuesta a la pregunta de negocio:** el árbol de decisión estima un precio de referencia por noche a partir de la zona, el tipo de espacio, la capacidad y las condiciones de reserva, con un error medio de 122,4 USD y una mediana del error del 33,6 % en la prueba. Mejora en 47,8 USD de MAE al modelo base, que representa lo que haría un anfitrión que compara con anuncios parecidos de su zona.
* **Dónde es útil:** en los alojamientos de 50 a 200 USD por noche, 515 de los 967 anuncios de la prueba, el MAE está entre 27,5 y 59,4 USD y la mediana del error entre 24,6 % y 30,6 %.
* **Dónde hay que tener cuidado:** en los alojamientos de más de 200 USD por noche, sobre todo en La Romana, el error en dólares es muy alto y el modelo tiende a predecir de menos; ahí solo sirve como orientación. En los de hasta 50 USD el error en dólares es bajo, pero en proporción al precio es el más alto, y el modelo tiende a predecir de más.
* **Explicabilidad:** el modelo se apoya sobre todo en la capacidad y la zona, lo que permite explicar al anfitrión de dónde sale el precio sugerido.

**Limitaciones:**

* No hay datos de ocupación: el modelo estima el precio habitual del mercado, no el precio óptimo.
* Los datos son de una sola recogida, sin estacionalidad.
* No hay ubicación exacta ni servicios del alojamiento, que pueden explicar parte del error en los alojamientos de lujo.
* Algunas etiquetas que ponen los anfitriones no son fiables (villas etiquetadas como habitación).
* Muchos anuncios con exactamente las mismas características tienen precios distintos: con estas variables hay una parte del precio que ningún modelo puede explicar.
* El árbol predice la media de cada hoja, lo que acerca sus predicciones a precios intermedios: tiende a predecir de más en los alojamientos baratos y de menos en los caros.

---
## 6. Estructura del repositorio
---

```
ML-Project-1/
├── README.md
├── requirements.txt                      # librerías y versiones utilizadas
├── .gitignore
├── data/
│   ├── raw/
│   │   └── Hospedajes_RD-CLEANED.csv     # dataset original (Mendeley Data)
│   └── processed/
│       ├── hospedajes_eda.csv            # datos limpios, generado por 01_EDA
│       ├── train.csv                     # entrenamiento, generado por 02_preparacion
│       └── test.csv                      # prueba, generado por 02_preparacion
├── docs/
│   └── diccionario_variables.md          # significado y uso de cada variable
├── images/                               # gráficos utilizados en la memoria
├── models/                               # explica por qué no se guarda el modelo
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_preparacion.ipynb
│   ├── 03_modelado.ipynb
│   ├── 04_hiperparametros.ipynb
│   ├── 05_evaluacion_final.ipynb
│   └── archivo_primera_entrega/          # notebooks de la primera entrega, como registro
├── reports/
│   └── Memoria_Grupo7_Precio_Airbnb_RD.pdf   # memoria del proyecto
└── html/
    ├── 01_EDA.html ... 05_evaluacion_final.html
    └── archivo_primera_entrega/
```

* `data/raw/`: dataset original, sin modificar.
* `data/processed/`: datos generados por los notebooks 01 y 02, que leen los notebooks siguientes.
* `notebooks/`: notebooks de la entrega final, uno por etapa.
* `notebooks/archivo_primera_entrega/` y `html/archivo_primera_entrega/`: versión de la primera entrega, como registro de los cambios realizados. No forman parte del proceso final.
* `html/`: cada notebook exportado a HTML, para consultarlo sin ejecutarlo.
* `docs/`: diccionario de variables.
* `images/`: gráficos generados por los notebooks y utilizados en la memoria.
* `models/`: el modelo final no se guarda porque se reentrena en segundos con el notebook 05.
* `reports/`: memoria del proyecto en PDF.

---
## 7. Instrucciones para ejecutar el proyecto
---

**Requisitos:** Python 3.11. Con Python 3.14, `ydata-profiling` falla al instalarse.

### 7.1. Clonar el repositorio

```bash
git clone https://github.com/danygs222/ML-Project-1.git
cd ML-Project-1
```

### 7.2. Crear un entorno e instalar las dependencias

Con conda:

```bash
conda create -n ml-cunef python=3.11
conda activate ml-cunef
pip install -r requirements.txt
```

O con venv, si Python 3.11 es la versión instalada:

```bash
python -m venv .venv
.venv\Scripts\activate        # en Windows
source .venv/bin/activate     # en macOS o Linux
pip install -r requirements.txt
```

`requirements.txt` fija las versiones con las que se ejecutaron los notebooks, para que los resultados sean reproducibles. `setuptools<81` es necesario porque `ydata-profiling` usa `pkg_resources`.

### 7.3. Ejecutar los notebooks

```bash
jupyter lab
```

Ejecutar los notebooks de `notebooks/` en orden, de `01_EDA` a `05_evaluacion_final`. El 01 genera `hospedajes_eda.csv`; el 02 lo lee y genera `train.csv` y `test.csv`, que usan los notebooks 03 a 05.

Los notebooks usan rutas relativas (`../data/...`), así que hay que conservar la estructura de carpetas. El dataset original se lee con la codificación `cp1252`.

También se pueden consultar los resultados sin ejecutar el código, en los archivos de `html/`.

---
## 8. Control de versiones
---

El proyecto se desarrolló con Git y GitHub. Cada integrante trabajó en su propia rama y los cambios se integraron en `main` mediante pull requests. La versión evaluable es la de la rama `main`.

---
## Referencias
---

Airbnb. (s. f.). *Use Smart Pricing to automatically adjust your prices based on demand*. https://www.airbnb.com/help/article/1168

Foroughifar, M., & Mehta, N. (2026). The challenges of deploying an algorithmic pricing tool: Evidence from Airbnb. *Marketing Science*. https://doi.org/10.1287/mksc.2024.0964

Grullón Jiménez, J. M., & Mariano, D. (2024). *Airbnb places in Dominican Republic* (Versión 1) [Conjunto de datos]. Mendeley Data. https://doi.org/10.17632/vpvbx5hypr.1

Presidencia de la República Dominicana. (2026, 8 de enero). *RD alcanza récord histórico en llegada: 1.4 millones de visitantes en diciembre y 11,676,901 en todo el año*. https://presidencia.gob.do/noticias/rd-alcanza-record-historico-en-llegada-14-millones-de-visitantes-en-diciembre-y-11676901

PriceLabs. (s. f.). *Plans and pricing*. https://hello.pricelabs.co/plans/

Vanian, J. (2015, 12 de noviembre). *Airbnb makes it easier for hosts to rake in the cash*. *Fortune*. https://fortune.com/2015/11/12/airbnb-prices-rent-money/