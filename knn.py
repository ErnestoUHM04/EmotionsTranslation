"""Clasificación de emociones mediante vecinos más cercanos."""

# EN este script se lleva a cabo la implementación de un clasificador KNN
# tenemos solamente la función de entrenamiento y predicción para KNN, en ella podemos juagar con los parametros
# :)

from sklearn.neighbors import KNeighborsClassifier
from mlp import RUTA_CSV_OG, RUTA_CSV_MFCC, RUTA_CSV_LPC
# la función de ejecutar pipeline se importa desde modelos_clasicos.py y se utiliza para entrenar y evaluar el modelo KNN
from modelos_clasicos import ejecutar_pipeline

# Selecciona RUTA_CSV_OG, RUTA_CSV_MFCC o RUTA_CSV_LPC.
RUTA_CSV = RUTA_CSV_LPC

# definimos auqi los parametros
def entrenar_modelo(x, y):
    """Ajusta KNN con cinco vecinos y distancia euclidiana."""
    K = 7 # número de vecinos a considerar en el clasificador KNN <------- CAMBIAR ESTE VALOR PARA PROBAR DIFERENTES CONFIGURACIONES
    # crea el clasificador KNN con los parámetros especificados
    modelo = KNeighborsClassifier(
        n_neighbors=K, # se define el parametro de vecinos a considerar
        algorithm="auto", # se selecciona automáticamente el algoritmo más adecuado
        leaf_size=30, # tamaño de la hoja para el árbol de búsqueda
        weights="distance", # todos los vecinos tienen el mismo peso
        metric="euclidean") # se utiliza la distancia euclidiana
    # ajusta el modelo KNN a los datos de entrenamiento
    modelo.fit(x, y)
    # imprime la configuración del modelo KNN
    print(f"Configuración KNN: {modelo.get_params()}")
    # devuelve el modelo para su uso posterior
    return modelo

# función de predicción para el modelo KNN
def predecir(modelo, x):
    # realiza la predicción utilizando el modelo KNN entrenado
    return modelo.predict(x)


if __name__ == "__main__":
    ejecutar_pipeline("KNN", entrenar_modelo, predecir, RUTA_CSV)