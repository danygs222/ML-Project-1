# models

El modelo final es un árbol de decisión (`DecisionTreeRegressor` con `max_depth=None`, `min_samples_leaf=10` y `random_state=42`) entrenado sobre el logaritmo del precio con `data/processed/train.csv`.

No se guarda en esta carpeta porque se entrena en pocos segundos al ejecutar `notebooks/05_evaluacion_final.ipynb`, y con la semilla fijada se obtiene siempre el mismo modelo (14 niveles y 206 hojas).
