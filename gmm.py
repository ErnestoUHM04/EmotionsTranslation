"""Clasificación supervisada con una mezcla gaussiana por emoción."""
# este será nuestro modelo PARAMETRICO, basado en mezclas gaussianas por clase
# es parametrico pues asume una distribución gaussiana para cada clase -> normal de los datos
# a diferencia de los NO PARAMETRICOS que no asumen una distribución específica para los datos

import numpy as np
from sklearn.mixture import GaussianMixture

from mlp import CLASES, RUTA_CSV_OG, RUTA_CSV_MFCC, RUTA_CSV_LPC
from modelos_clasicos import ejecutar_pipeline

# Selecciona RUTA_CSV_OG, RUTA_CSV_MFCC o RUTA_CSV_LPC.
RUTA_CSV = RUTA_CSV_MFCC

# función de entrenamiento para el modelo GMM
def entrenar_modelo(x, y):
    """Ajusta una mezcla por clase y calcula sus probabilidades a priori."""
    # lista para almacenar los modelos GMM de cada clase
    # lista para almacenar los log-priores de cada clase
    modelos = []
    log_priores = []
    # recorre cada clase y ajusta un GMM a sus muestras
    for indice, emocion in enumerate(CLASES):
        # selecciona las muestras correspondientes a la clase actual
        muestras = x[y == indice]
        if len(muestras) < 2:
            raise ValueError(f"Se necesitan al menos dos muestras para {emocion}.")
        # ESTA ES LA PARTE DONDE SE CREA Y AJUSTA EL GMM PARA LA CLASE ACTUAL
        # IMPORTANTE
        # crea el modelo GMM con dos componentes y covarianza diagonal
        modelo = GaussianMixture(
            n_components=2, # número de componentes gaussianas en el GMM
            covariance_type="diag", # tipo de covarianza diagonal
            tol=1e-3, # tolerancia para la convergencia del algoritmo EM
            reg_covar=1e-6, # regularización para la covarianza
            max_iter=100, # número máximo de iteraciones para el algoritmo EM
            n_init=1, # número de inicializaciones del algoritmo EM
            init_params="kmeans", # método de inicialización de los parámetros del GMM
            random_state=42,
            verbose=0, # nivel de verbosidad del algoritmo EM
            verbose_interval=10 # intervalo de verbosidad del algoritmo EM
        )
        # ajusta el modelo GMM a las muestras de la clase actual
        modelo.fit(muestras)
        # verifica si el modelo GMM ha convergido correctamente
        if not modelo.converged_:
            raise RuntimeError(f"El GMM de {emocion} no convergió.")
        modelos.append(modelo)
        log_priores.append(float(np.log(len(muestras) / len(y))))
        print(
            f"GMM {emocion}: {len(muestras)} muestras, "
            f"2 componentes, {modelo.n_iter_} iteraciones, prior={len(muestras) / len(y):.4f}"
        )
        # imprime un resumen del modelo GMM ajustado para la clase actual
        # RETORNAMOS LOS MODELOS Y LOG-PRIORES DE CADA CLASE AL FINAL DE LA FUNCIÓN
    return {"modelos": modelos, "log_priores": np.array(log_priores), "clases": list(CLASES)}

# función de predicción para el modelo GMM
def predecir(modelo, x):
    """Selecciona la clase con mayor log-verosimilitud más log-prior."""
    # calcula las puntuaciones de log-verosimilitud más log-prior para cada clase
    puntuaciones = np.column_stack([
        mezcla.score_samples(x) + prior
        for mezcla, prior in zip(modelo["modelos"], modelo["log_priores"])
    ])
    # selecciona la clase con la mayor puntuación para cada muestra
    return np.argmax(puntuaciones, axis=1)


if __name__ == "__main__":
    ejecutar_pipeline("GMM", entrenar_modelo, predecir, RUTA_CSV)