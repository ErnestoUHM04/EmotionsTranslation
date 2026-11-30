"""Clasificación supervisada con una mezcla gaussiana por emoción."""
# este será nuestro modelo PARAMETRICO, basado en mezclas gaussianas por clase
# es parametrico pues asume una distribución gaussiana para cada clase -> normal de los datos
# a diferencia de los NO PARAMETRICOS que no asumen una distribución específica para los datos

import numpy as np
from sklearn.mixture import GaussianMixture

from mlp import CLASES, RUTA_CSV_OG, RUTA_CSV_MFCC, RUTA_CSV_LPC
from modelos_clasicos import ejecutar_pipeline

# Selecciona RUTA_CSV_OG, RUTA_CSV_MFCC o RUTA_CSV_LPC.
RUTA_CSV = RUTA_CSV_OG

# Elegidas por macro-F1 de validación entre 1-4 componentes, covarianzas
# diag/tied, regularizaciones 1e-4 a 1e-1 e inicializaciones kmeans/random.
CONFIGURACIONES_GMM = {
    RUTA_CSV_MFCC: {
        "n_components": 3,
        "covariance_type": "diag",
        "reg_covar": 1e-2,
        "init_params": "kmeans",
    },
    RUTA_CSV_LPC: {
        "n_components": 3,
        "covariance_type": "tied",
        "reg_covar": 1e-1,
        "init_params": "kmeans",
    },
    RUTA_CSV_OG: {
        "n_components": 2,
        "covariance_type": "diag",
        "reg_covar": 1e-1,
        "init_params": "random",
    },
}
SEMILLA_GMM = 42

# función de entrenamiento para el modelo GMM
def entrenar_modelo(x, y):
    """Ajusta una mezcla por clase y calcula sus probabilidades a priori."""
    if RUTA_CSV not in CONFIGURACIONES_GMM:
        raise ValueError(f"No hay configuración GMM para: {RUTA_CSV}")

    configuracion = CONFIGURACIONES_GMM[RUTA_CSV]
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
            **configuracion,
            tol=1e-3,
            max_iter=300,
            n_init=3,
            random_state=SEMILLA_GMM,
            verbose=0,
            verbose_interval=10,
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
            f"{modelo.n_components} componentes, {modelo.covariance_type}, "
            f"{modelo.n_iter_} iteraciones, prior={len(muestras) / len(y):.4f}"
        )
        # imprime un resumen del modelo GMM ajustado para la clase actual
        # RETORNAMOS LOS MODELOS Y LOG-PRIORES DE CADA CLASE AL FINAL DE LA FUNCIÓN
    return {
        "modelos": modelos,
        "log_priores": np.array(log_priores),
        "clases": list(CLASES),
        "parametros": {
            **configuracion,
            "tol": 1e-3,
            "max_iter": 300,
            "n_init": 3,
            "random_state": SEMILLA_GMM,
        },
    }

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