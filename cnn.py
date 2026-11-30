# USAMOS KERAS PARA CONSTRUIR REDES NEURONALES CONVOLUCIONALES (CNN)
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from pathlib import Path
import json
import random
import sys
import traceback

import joblib
import numpy as np
from keras.models import Sequential
from keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Input
from keras.callbacks import EarlyStopping
from keras.optimizers import Adam
from keras.utils import set_random_seed
from sklearn.preprocessing import StandardScaler

from mlp import ( # reutilizamos constantes y funciones de mlp.py para mantener consistencia y evitar duplicación de código
    CLASES,
    RUTA_CSV_OG,
    RUTA_CSV_MFCC,
    RUTA_CSV_LPC,
    SEMILLA_DIVISION,
    SalidaDuplicada,
    cargar_datos,
    evaluar_clasificacion,
    separar_por_actriz,
)

# La división se mantiene igual a la del MLP para que las métricas sean
# comparables. Cada conjunto usa su propia inicialización CNN; modifica aquí
# una semilla si quieres probar otra sin alterar las demás rutas.
SEMILLAS_MODELO_CNN = {
    RUTA_CSV_MFCC: 7,
    RUTA_CSV_LPC: 95,
    RUTA_CSV_OG: 24,
}
TASA_APRENDIZAJE_CNN = 1e-3
EPOCAS_MAXIMAS_CNN = 50
TAMANO_LOTE_CNN = 32


def crear_modelo(numero_caracteristicas):
    """Construye y compila una CNN 1D para los vectores de características de audio."""
    # Las tres capas de pooling reducen la longitud a la mitad cada vez.
    if numero_caracteristicas < 8:
        raise ValueError("La CNN requiere al menos 8 características por audio.")

    # DEFINIMOS LA ARQUITECTURA DE LA CNN
    # LE PODEMOS METER MÁS CAPAS CONVOLUCIONALES Y DE POOLING SI QUEREMOS :)
    cnn = Sequential()

    # CAPA CONVOLUCIONAL
    # Los 32 filtros recorren grupos de 3 valores del vector de características.
    # padding='same' conserva su longitud; cada audio tiene un canal.
    # El orden de las columnas afecta las vecindades que ve la convolución.
    cnn.add(Input(shape=(numero_caracteristicas, 1)))
    cnn.add(Conv1D(32, 3, padding='same', activation='relu'))
    # La función de activación puede ser:
    # 'relu' es comúnmente usada en capas convolucionales
    # 'sigmoid' o 'softmax' se usan en la capa de salida dependiendo del problema

    # CAPA DE MAX POOLING
    # AÑADIMOS LA CAPA DE MAX POOLING DESPUÉS DE LA PRIMERA CAPA CONVOLUCIONAL
    # esta capa reduce la dimensionalidad de la salida de la capa convolucional anterior
    cnn.add(MaxPooling1D(pool_size=2))

    # OTRA CAPA CONVOLUCIONAL (OPCIONAL)
    # Aprende combinaciones de los patrones detectados en el vector anterior.
    cnn.add(Conv1D(64, 3, padding='same', activation='relu'))
    cnn.add(MaxPooling1D(pool_size=2))

    # OTRA CAPA CONVOLUCIONAL (OPCIONAL)
    # Una tercera capa puede aprender combinaciones de patrones más complejas.
    cnn.add(Conv1D(128, 3, padding='same', activation='relu'))
    cnn.add(MaxPooling1D(pool_size=2))

    # APLANAMOS LA SALIDA
    # APLANAMOS LA SALIDA DE LAS CAPAS CONVOLUCIONALES Y DE POOLING
    # ESTO CONVIERTE LA SALIDA EN UN VECTOR 1D PARA LA CAPA COMPLETAMENTE CONECTADA
    cnn.add(Flatten())
    # CAPA COMPLETAMENTE CONECTADA
    # ESTA CAPA COMBINA TODAS LAS CARACTERÍSTICAS DETECTADAS POR LAS CAPAS ANTERIORES
    # Y PERMITE QUE LA RED APRENDA RELACIONES MÁS COMPLEJAS ENTRE ELLAS
    cnn.add(Dense(units=128, activation='relu'))
    # Una salida por emoción; softmax produce probabilidades que suman 1.
    cnn.add(Dense(units=len(CLASES), activation='softmax'))

    # COMPILAMOS EL MODELO
    # LA FUNCIÓN DE PÉRDIDA 'binary_crossentropy' SE USA PARA PROBLEMAS DE CLASIFICACIÓN BINARIA
    # Aquí usamos sparse_categorical_crossentropy para varias clases con etiquetas enteras.
    # EL OPTIMIZADOR puede ser:
    # 'adam' es eficiente y generalmente funciona bien
    # 'sgd' es el descenso de gradiente estocástico clásico
    # 'rmsprop' es útil para problemas con gradientes ruidosos o no estacionarios
    # 'adagrad' es útil para problemas con características dispersas
    # 'adadelta' es una extensión de 'adagrad' que busca mejorar su rendimiento en problemas con gradientes escasos

    # la perdida puede ser:
    # 'binary_crossentropy' para clasificación binaria
    # 'categorical_crossentropy' para clasificación multiclase
    # 'mean_squared_error' para regresión

    # la métrica puede ser:
    # 'accuracy' para precisión
    # 'precision' para precisión positiva
    # 'recall' para sensibilidad
    # 'f1_score' para la medida F1

    cnn.compile(
        optimizer=Adam(learning_rate=TASA_APRENDIZAJE_CNN),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy'],
    )

    return cnn


def main():
    """Carga las características, entrena la CNN y evalúa los audios de prueba."""
    ruta = RUTA_CSV_OG
    nombres_vectores = {
        RUTA_CSV_OG: "ALL",
        RUTA_CSV_MFCC: "MFCC",
        RUTA_CSV_LPC: "LPC",
    }
    if ruta not in nombres_vectores:
        raise ValueError(f"No se reconoce el archivo de características: {ruta}")

    nombre = f"CNN_{nombres_vectores[ruta]}_{datetime.now().strftime('%Y%m%d')}"
    #CAMBIAR PATH PARA LAS PRUEBAS CON ACTRICES DE HABLA HISPANA
    carpeta = Path("models_prueba") / nombre
    carpeta.mkdir(parents=True, exist_ok=True)

    with (carpeta / f"{nombre}_salida.txt").open("w", encoding="utf-8") as archivo:
        with redirect_stdout(SalidaDuplicada(sys.stdout, archivo)), redirect_stderr(
            SalidaDuplicada(sys.stderr, archivo)
        ):
            try:
                entrenar_y_guardar(ruta, carpeta, nombre)
            except Exception:
                traceback.print_exc(file=archivo)
                raise


def entrenar_y_guardar(ruta, carpeta, nombre):
    if ruta not in SEMILLAS_MODELO_CNN:
        raise ValueError(f"No hay semilla CNN configurada para: {ruta}")

    semilla_modelo = SEMILLAS_MODELO_CNN[ruta]
    random.seed(semilla_modelo)
    np.random.seed(semilla_modelo)
    set_random_seed(semilla_modelo)

    print(f"Semilla de división: {SEMILLA_DIVISION}")
    print(f"Semilla del modelo CNN: {semilla_modelo}")
    x, y, columnas_caracteristicas, actrices = cargar_datos(ruta, incluir_actores=True)
    entrenamiento, validacion, prueba = separar_por_actriz(x, y, actrices)
    x_entrenamiento, y_entrenamiento = x[entrenamiento], y[entrenamiento]
    x_validacion, y_validacion = x[validacion], y[validacion]
    x_prueba, y_prueba = x[prueba], y[prueba]

    # Ajusta la escala solo con entrenamiento y la aplica a validación y prueba.
    escalador = StandardScaler()
    x_entrenamiento = escalador.fit_transform(x_entrenamiento)
    x_validacion = escalador.transform(x_validacion)
    x_prueba = escalador.transform(x_prueba)

    # Conv1D espera (audios, características, canales), con un canal por vector.
    # Estas posiciones son características agregadas, no instantes de tiempo:
    # la CNN explora relaciones entre columnas vecinas en el orden del CSV.
    x_entrenamiento = x_entrenamiento[..., None]
    x_validacion = x_validacion[..., None]
    x_prueba = x_prueba[..., None]

    cnn = crear_modelo(len(columnas_caracteristicas))

    # MOSTRAMOS EL RESUMEN DEL MODELO
    cnn.summary()

    # ENTRENAMOS EL MODELO.  <---- el diablo, AQUÍ LE METEMOS LOS DATOS
    # Detiene el entrenamiento tras 8 épocas sin mejora de la pérdida de validación.
    # Recupera los pesos de la época con la menor pérdida de validación.
    parada_temprana = EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True,
    )

    # epochs limita los recorridos; batch_size controla las muestras por actualización.
    # Validación utiliza actrices distintas a las de entrenamiento y prueba.
    cnn.fit(
        x_entrenamiento,
        y_entrenamiento,
        epochs=EPOCAS_MAXIMAS_CNN,
        batch_size=TAMANO_LOTE_CNN,
        validation_data=(x_validacion, y_validacion),
        callbacks=[parada_temprana],
        verbose=1,
    )

    # La prueba no participa en el ajuste de pesos ni en la parada temprana.
    perdida, exactitud = cnn.evaluate(x_prueba, y_prueba, verbose=0)
    print(f"\nPérdida en prueba: {perdida:.4f}")
    print(f"Exactitud en prueba: {exactitud:.4f}")

    probabilidades = cnn.predict(x_prueba, verbose=0)
    y_predicha = np.argmax(probabilidades, axis=1)
    evaluar_clasificacion(
        y_prueba, y_predicha, carpeta / f"{nombre}_matriz_confusion.png"
    )

    cnn.save(carpeta / f"{nombre}.keras")
    cnn.save(carpeta / f"{nombre}.h5")
    joblib.dump(escalador, carpeta / f"{nombre}_escalador.pkl")
    with (carpeta / f"{nombre}_metadatos.json").open("w", encoding="utf-8") as archivo:
        json.dump(
            {
                "caracteristicas": columnas_caracteristicas,
                "clases": CLASES,
                "vector": ruta.name if hasattr(ruta, "name") else Path(ruta).name,
                "semilla_division": SEMILLA_DIVISION,
                "semilla_modelo": semilla_modelo,
                "tasa_aprendizaje": TASA_APRENDIZAJE_CNN,
                "epocas_maximas": EPOCAS_MAXIMAS_CNN,
                "tamano_lote": TAMANO_LOTE_CNN,
                "arquitectura": [
                    "Conv1D(32, kernel=3, padding=same, ReLU)",
                    "MaxPooling1D(2)",
                    "Conv1D(64, kernel=3, padding=same, ReLU)",
                    "MaxPooling1D(2)",
                    "Conv1D(128, kernel=3, padding=same, ReLU)",
                    "MaxPooling1D(2)",
                    "Dense(128, ReLU)",
                    "Dense(4, softmax)",
                ],
                "actrices_entrenamiento": sorted(
                    np.unique(actrices[entrenamiento]).tolist()
                ),
                "actrices_validacion": sorted(
                    np.unique(actrices[validacion]).tolist()
                ),
                "actrices_prueba": sorted(
                    np.unique(actrices[prueba]).tolist()
                ),
            },
            archivo,
            ensure_ascii=False,
            indent=2,
        )
    print(f"\nModelo y salida guardados en: {carpeta}")


if __name__ == "__main__":
    main()
