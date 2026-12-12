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
## 1.Descripción del problema de negocio
---

Según la Presidencia de la República Dominicana (2026), en 2025 el país recibió 11.676.901 visitantes, un récord histórico (Presidencia de la República Dominicana, 2026). El crecimiento de la actividad turística ha favorecido el desarrollo de diferentes alternativas de alojamiento, entre ellas las viviendas de alquiler turístico publicadas en plataformas como Airbnb.

Para los propietarios y pequeños anfitriones, establecer un precio adecuado por noche es una decisión importante. Un precio demasiado elevado puede reducir la competitividad del alojamiento frente a otras opciones similares, mientras que uno demasiado bajo puede suponer una pérdida de ingresos. 

Actualmente, muchos de esos anuncios los gestionan mediante comparaciones manuales con otros o utilizando herramientas de recomendación de precios. Sin embargo, estas alternativas pueden resultar subjetivas, poco transparentes o tener un coste adicional.

En referencia a lo anterior, se propone desarrollar un modelo de Aprendizaje Automático que permita estimar un precio de referencia por noche a partir de las características de cada alojamiento y de las condiciones del mercado turístico dominicano. 

**Pregunta de negocio:** 

¿Qué precio por noche es coherente con el mercado para un alojamiento con unas características dadas (tipo, zona, capacidad, habitaciones, baños y condiciones de reserva)?

El objetivo es ofrecer una estimación que sirva de referencia a los anfitriones para tomar decisiones de fijación de precios. 

---
### Carencias de las soluciones actuales

* **Fijación del precio a mano** comparando anuncios parecidos es lento, subjetivo y difícil de hacer bien cuando el mercado tiene miles de anuncios. De acuerdo con Vanian (2015), la propia Airbnb reconoció que ajustar los precios a mano suponía demasiado trabajo para sus anfitriones.
* **Herramientas de recomendación de las plataformas:** las sugerencias no siempre permiten conocer que variables influyen en el precio ni como se calcula la recomendacion. Además, según Foroughifar y Mehta (2026), su adopción es baja porque los anfitriones desconfían de su rendimiento. 
* **Las herramientas comerciales de precios dinámicos** son de pago (PriceLabs, s.f.) y están pensadas sobre todo para gestores profesionales con muchos anuncios.

Un modelo explicable entrenado con datos del mercado dominicano permitiría a un anfitrión pequeño obtener una referencia de precios basadas en las características de sus alojamientos. 

---
### 2. Origen y descripción de los datos
---

Para desarrollar el proyecto utilizamos el conjunto de datos de Airbnb Places in Dominican Republic, publicado por Grullón Jiménez y Mariano (2024) en Mendeley Data.

* **Nombre:** Airbnb Places in Dominican Republic
* **Autor:** Juan Manuel Grullón Jiménez y Deyslen Mariano.
* **Publicado en:** Mendeley Data.
* **Fecha de publicación:** junio de 2024 
* **Versión:** 1
* **Enlace:** https://data.mendeley.com/datasets/vpvbx5hypr/1
* **DOI:** 10.17632/vpvbx5hypr.1
* **Archivo utilizado:** `Hospedajes_RD-CLEANED.csv`.
* **Formato:** CSV.
* **Codificación:** cp1252.

El conjunto de datos contiene información sobre anuncios de alojamientos turísticos en República Dominicana, incluyendo características como el tipo de alojamiento, la ubicación, la capacidad máxima de huéspedes, las habitaciones, las camas, los baños, las condiciones de reserva y el precio por noche.

El autor publica dos versiones: `Hospedajes_RD-CLEANED`, que es el dataset original limpio, y `Hospedajes_RD-RAW`, con los valores ausentes rellenados mediante KNN. Usamos la versión `CLEANED` para realizar nosotros el tratamiento de ausentes y justificar las decisiones tomadas durante el análisis exploratorio, sin partir de una versión cuyos valores ya hubieran sido imputados.

---

### Ventajas del conjunto de datos

* Incluye alojamientos de las principales zonas turísticas de República Dominicana.
* Contiene información sobre precios y características relevantes para estimar el valor de un alojamiento
* Tiene un tamaño adecuado para realizar un análisis exploratorio y desarrollar modelos de predicción
* Procede de una fuente académica que proporciona un DOI, lo que facilita su identificación y consulta.

---

### Desventajas
* Datos temporales: corresponden a una única recogida, por lo que no permiten analizar directamente la evolución temporal ni la estacionalidad de los precios.
* Valores ausentes: algunos datos faltantes aparecen representados mediante el texto No encontrado, en lugar de celdas vacías.
* Problemas de calidad: se identificaron registros duplicados, identificadores dañados y valores erróneos o inconsistentes.
* Distribución geográfica desigual: algunas ubicaciones concentran una mayor cantidad de anuncios que otras.
* Información limitada: no se incluyen coordenadas geográficas ni información detallada sobre determinados servicios y características del alojamiento que también podrían influir en el precio.

Estas limitaciones se han tenido en cuenta durante el análisis exploratorio y en las decisiones de preparación de los datos.

---
## 3. Planteamiento del problema en términos de Aprendizaje Automático
---

El proyecto se plantea como un problema de **aprendizaje supervisado de regresión**, ya que buscamos predecir una variable numérica continua: el precio por noche de un alojamiento expresado en dólares estadounidenses (USD).

---
### Variable objetivo (target)

La variable objetivo es PRECIO_USD, que representa el precio por noche del alojamiento.

Durante el EDA observamos que esta variable presenta una distribución muy asimétrica hacia la derecha, debido a la existencia de alojamientos con precios considerablemente superiores a la mayoría.

Por este motivo, se plantea utilizar su transformación logarítmica, log(PRECIO_USD), como variable objetivo durante el entrenamiento. Posteriormente, las predicciones se transformarán nuevamente a dólares para facilitar su interpretación.

---
### Variables predictoras (features)

Se han identificado las siguientes variables como candidatas para explicar el precio:

* Capacidad: MAX_HUESPEDES, que indica el número máximo de personas que puede alojar el establecimiento.
* Tipo de espacio: ESPACIO_ALOJAMIENTO, que diferencia entre alojamientos completos y habitaciones.
* Ubicación: UBICACION, que recoge la zona geográfica en la que se encuentra el alojamiento.
* Condiciones del anuncio: variables relacionadas con la condición de superanfitrión, la reserva inmediata, la llegada autónoma y la cancelación gratuita.
* Número de baños: CANTIDAD_BAÑOS, cuya utilidad se comprobará comparando los resultados de los modelos con y sin esta variable.

---
## 4. Análisis exploratorio de datos (EDA)
---

El análisis exploratorio se ha desarrollado mediante un notebook de Jupyter, con el objetivo de conocer la estructura del conjunto de datos, evaluar su calidad, identificar patrones y estudiar las relaciones entre las características de los alojamientos y sus precios.

El dataset original contiene 5.038 registros y 23 columnas.

Durante el EDA se han trabajado los siguientes aspectos:

* **Conocimiento del conjunto de datos:** dimensiones, estructura y tipos de variables.
* **Calidad de los datos:** identificación de duplicados, valores erróneos, inconsistencias y valores ausentes.
* **Detección de valores atípicos:** aplicación de los métodos IQR y Z-score, junto con la revisión de los casos identificados.
* **Análisis de distribuciones:** estudio de variables numéricas y categóricas, incluyendo la transformación logarítmica del precio.
* **Análisis de relaciones:** comparación de precios según ubicación, capacidad, tipo de espacio y condiciones del anuncio.
* **Correlaciones:** estudio de la relación entre las variables de tamaño y el precio.
* **Conclusiones y decisiones:** justificación de las acciones de limpieza, conservación, transformación y selección de variables.

El notebook recoge los resultados, las visualizaciones y las decisiones tomadas en cada apartado. Las principales conclusiones son:

* **La ubicación** es la variable que más separa los precios: la mediana va de 55 USD en Samaná a 850 USD en La Romana.
* **La capacidad:** el precio sube con el número de huéspedes, de 49 USD en alojamientos para 2 a 644,5 USD en los de 11 a 16, y no de forma proporcional: a partir de 7 huéspedes también sube el precio por persona.
* **El tipo de espacio:** un alojamiento entero tiene una mediana de 99 USD frente a 58 USD de una habitación.
* **Las condiciones de reserva y el distintivo de superanfitrión** se asocian a diferencias menores, de 8 a 30 USD en la mediana.
* **El tipo de alojamiento y aceptar mascotas** apenas separan precios, y las etiquetas que ponen los anfitriones no siempre son fiables.

---
## 5. Plan de trabajo
---

El proyecto se desarrollará de forma progresiva, siguiendo las distintas fases del proceso de Aprendizaje Automático.

| Fase | Objetivo |
|---|---|
| 1. Formulación del problema | Identificación del problema de negocio y definición del objetivo de predicción. | 
| 2. Obtención y comprensión de los datos | Selección del dataset e identificación de sus variables. |
| 3. Análisis exploratorio (EDA) | Análisis de tipos, distribuciones, valores ausentes, errores, duplicados, valores atípicos y relaciones entre variables. | 
| 4. Preparación de los datos | Limpieza, selección de variables y definición de las transformaciones necesarias para el modelado. | 
| 5. Entrenamiento de modelos | Desarrollo de modelos de regresión y comparación de diferentes alternativas. |
| 6. Selección de hiperparámetros | Ajuste de los hiperparámetros del árbol de decisión (profundidad máxima y mínimo de anuncios por hoja) mediante validación cruzada sobre el conjunto de entrenamiento. | 
| 7. Evaluación de resultados | Evaluación del rendimiento mediante métricas de error y análisis de las predicciones. |
| 8. Conclusiones | Interpretación de los resultados y valoración de la utilidad del modelo para el problema de negocio. | 

---
## 6. Estructura del repositorio
---

ML-Project-1/
├── README.md
├── requirements.txt                      # librerías necesarias
├── .gitignore
├── data/
│   └── raw/
│       └── Hospedajes_RD-CLEANED.csv     # dataset original (Mendeley Data)
├── notebooks/
│   ├── 01_EDA.ipynb                      # análisis exploratorio, decisiones y conclusiones
│   └── archivo_primera_entrega/          # versión de la primera entrega, como registro
└── html/
    ├── 01_EDA.html
    └── archivo_primera_entrega/

---

### Descripción de los directorios y archivos

* `data/raw/`: contiene el conjunto de datos original utilizado en el proyecto.
* `notebooks/`: contiene los notebooks de Jupyter con los análisis realizados.
* `notebooks/archivo_primera_entrega/` y `html/archivo_primera_entrega/`: conservan la versión entregada en la primera entrega, como registro de los cambios realizados.
* `html/`: contiene las versiones HTML de los notebooks para facilitar su consulta sin necesidad de ejecutarlos.
* `README.md`: describe el problema de negocio, el origen de los datos, el enfoque técnico, el plan de trabajo y las instrucciones de ejecución.
* `requirements.txt`: recoge las dependencias de Python necesarias para ejecutar el proyecto.
* `.gitignore`: indica los archivos que Git no debe incluir en el repositorio.

---
## 7. Instrucciones para ejecutar el proyecto
---

Para reproducir el análisis exploratorio es necesario disponer de Python y Jupyter Notebook o JupyterLab.

### 7.1. Clonar el repositorio

Desde una terminal, ejecutar:

    git clone https://github.com/danygs222/ML-Project-1.git
    cd ML-Project-1

### 7.2. Crear un entorno virtual (recomendado)

    python -m venv .venv

Para activar el entorno en Windows:

    .venv\Scripts\activate

Para activarlo en macOS o Linux:

    source .venv/bin/activate

### 7.3. Instalar las dependencias

    pip install -r requirements.txt

### 7.4. Ejecutar el notebook

Desde el directorio principal del proyecto, iniciar JupyterLab:

    jupyter lab

Una vez abierto, acceder a `notebooks/01_EDA.ipynb` y ejecutar las celdas en orden.

**Importante:** el notebook utiliza la ruta relativa `../data/raw/Hospedajes_RD-CLEANED.csv` para cargar los datos y la codificación `cp1252` para leer correctamente los caracteres especiales del archivo. Es necesario conservar la estructura de directorios indicada para que la lectura del dataset funcione correctamente.

También se puede consultar el análisis sin ejecutar el código mediante el archivo HTML disponible en el directorio `html/`.

--- 
## 8. Control de versiones
---

El desarrollo del proyecto se realiza mediante Git y GitHub, utilizando ramas independientes para los integrantes del grupo y una rama principal (`main`) que contiene la versión integrada del trabajo.

El repositorio permite mantener un registro de los cambios realizados mediante commits y facilita la colaboración entre los integrantes del equipo.

Repositorio del proyecto: https://github.com/danygs222/ML-Project-1

---
## Referencias
---

Foroughifar, M., & Mehta, N. (2026). The challenges of deploying an algorithmic pricing tool: Evidence from Airbnb. *Marketing Science*. https://doi.org/10.1287/mksc.2024.0964

Grullón Jiménez, J. M., & Mariano, D. (2024). *Airbnb places in Dominican Republic* (Versión 1) [Conjunto de datos]. Mendeley Data. https://doi.org/10.17632/vpvbx5hypr.1

Presidencia de la República Dominicana. (2026, 8 de enero). *RD alcanza récord histórico en llegada: 1.4 millones de visitantes en diciembre y 11,676,901 en todo el año*. https://presidencia.gob.do/noticias/rd-alcanza-record-historico-en-llegada-14-millones-de-visitantes-en-diciembre-y-11676901

PriceLabs. (s. f.). *Plans and pricing*. Recuperado el 12 de diciembre de 2026, de https://hello.pricelabs.co/plans/

Vanian, J. (2015, 12 de noviembre). *Airbnb makes it easier for hosts to rake in the cash*. *Fortune*. https://fortune.com/2015/11/12/airbnb-prices-rent-money/
