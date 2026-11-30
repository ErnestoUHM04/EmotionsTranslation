"""Clasificación de emociones mediante vecinos más cercanos."""

# EN este script se lleva a cabo la implementación de un clasificador KNN
# tenemos solamente la función de entrenamiento y predicción para KNN, en ella podemos juagar con los parametros
# :)

from sklearn.neighbors import KNeighborsClassifier
from mlp import RUTA_CSV_OG, RUTA_CSV_MFCC, RUTA_CSV_LPC
# la función de ejecutar pipeline se importa desde modelos_clasicos.py y se utiliza para entrenar y evaluar el modelo KNN
from modelos_clasicos import ejecutar_pipeline

# Selecciona RUTA_CSV_OG, RUTA_CSV_MFCC o RUTA_CSV_LPC.
RUTA_CSV = RUTA_CSV_OG

# Seleccionados con validación macro-F1, sin consultar el conjunto de prueba:
# se evaluaron K impares de 1 a 41, pesos uniform/distance y distancias
# euclidiana/manhattan sobre cada vector.
CONFIGURACIONES_KNN = {
    RUTA_CSV_MFCC: {"n_neighbors": 29, "weights": "uniform", "metric": "manhattan"},
    RUTA_CSV_LPC: {"n_neighbors": 1, "weights": "uniform", "metric": "euclidean"},
    RUTA_CSV_OG: {"n_neighbors": 35, "weights": "uniform", "metric": "euclidean"},
}

# definimos aquí los parámetros
def entrenar_modelo(x, y):
    """Ajusta KNN con la configuración validada para el vector activo."""
    if RUTA_CSV not in CONFIGURACIONES_KNN:
        raise ValueError(f"No hay configuración KNN para: {RUTA_CSV}")

    configuracion = CONFIGURACIONES_KNN[RUTA_CSV]
    modelo = KNeighborsClassifier(
        **configuracion,
        algorithm="auto",
        leaf_size=30,
    )
    # ajusta el modelo KNN a los datos de entrenamiento
    modelo.fit(x, y)
    # imprime la configuración del modelo KNN
    print(f"Vector KNN: {RUTA_CSV}")
    print(f"Configuración KNN: {modelo.get_params()}")
    # devuelve el modelo para su uso posterior
    return modelo

# función de predicción para el modelo KNN
def predecir(modelo, x):
    # realiza la predicción utilizando el modelo KNN entrenado
    return modelo.predict(x)


if __name__ == "__main__":
    ejecutar_pipeline("KNN", entrenar_modelo, predecir, RUTA_CSV)