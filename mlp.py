# USAMOS KERAS PARA CONSTRUIR UNA RED NEURONAL MULTICAPA (MLP)
# Este modelo clasifica las características numéricas de cada audio en una emoción.

import numpy as np
import pandas as pd
from keras import Sequential
from keras.callbacks import EarlyStopping
from keras.layers import Dense, Dropout, Input
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import tensorflow as tf

gpus = tf.config.list_physical_devices("GPU")
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

# RUTA AL CSV GENERADO POR Caracteristicas.py.
RUTA_CSV = "caracteristicas_ravdess.csv"
# Nombre de la columna que contiene la clase correcta de cada audio.
ETIQUETA = "emocion"
# Orden fijo para convertir cada emoción a un entero (0, 1, 2 o 3).
CLASES = ["Neutral", "Felicidad", "Tristeza", "Enojo"]
# Estas columnas identifican el audio, pero no son características para aprender.
COLUMNAS_ID = {"archivo", "actor", "emocion_codigo", ETIQUETA}


def cargar_datos(ruta_csv=RUTA_CSV):
    """Carga características numéricas y convierte emociones a etiquetas enteras."""
    # read_csv convierte cada fila del archivo en una muestra del conjunto de datos.
    df = pd.read_csv(ruta_csv)

    # La etiqueta es necesaria para que el modelo conozca la respuesta esperada.
    if ETIQUETA not in df.columns:
        raise ValueError(f"El CSV debe incluir la columna '{ETIQUETA}'.")

    # Seleccionamos solo números; se excluyen identificadores numéricos como actor.
    columnas_caracteristicas = [
        columna
        for columna in df.select_dtypes(include=np.number).columns
        if columna not in COLUMNAS_ID
    ]

    if not columnas_caracteristicas:
        raise ValueError("El CSV no contiene características numéricas.")

    # Evita entrenar con etiquetas distintas a las cuatro definidas para el proyecto.
    desconocidas = set(df[ETIQUETA].dropna().unique()) - set(CLASES)
    if desconocidas:
        raise ValueError(f"Se encontraron emociones no reconocidas: {desconocidas}")

    # NaN e infinitos no son valores válidos para la red; se descartan sus filas.
    datos = df[columnas_caracteristicas].replace([np.inf, -np.inf], np.nan)
    datos[ETIQUETA] = df[ETIQUETA]
    datos = datos.dropna()

    if datos.empty:
        raise ValueError("No hay filas completas para entrenar el modelo.")

    # Se requiere al menos una muestra de cada emoción para la división estratificada.
    etiquetas_presentes = set(datos[ETIQUETA].unique())
    clases_faltantes = set(CLASES) - etiquetas_presentes
    if clases_faltantes:
        raise ValueError(f"Faltan ejemplos de estas emociones: {clases_faltantes}")

    # x tiene forma (número de audios, número de características).
    # y contiene índices enteros porque se usa sparse_categorical_crossentropy.
    x = datos[columnas_caracteristicas].to_numpy(dtype=np.float32)
    y = datos[ETIQUETA].map({clase: indice for indice, clase in enumerate(CLASES)})
    y = y.to_numpy(dtype=np.int32)

    return x, y, columnas_caracteristicas


def crear_modelo(numero_caracteristicas):
    """Construye la MLP; las capas Dense conectan todas las neuronas anteriores."""
    # Input define el número de valores de entrada por audio (p. ej., MFCC, LPC, etc.).
    modelo = Sequential(
        [
            Input(shape=(numero_caracteristicas,)),
            # 128 neuronas para aprender combinaciones de las características.
            # ReLU introduce no linealidad; aumentar unidades eleva capacidad y costo.
            Dense(128, activation="relu"),
            # Desactiva al azar el 30% de las salidas durante entrenamiento
            # para reducir sobreajuste; no se aplica al evaluar o predecir.
            Dropout(0.3),
            # Segunda capa oculta de 64 neuronas; puede ajustarse la capacidad del modelo.
            Dense(64, activation="relu"),
            # Una salida por emoción. Softmax produce probabilidades que suman 1.
            Dense(len(CLASES), activation="softmax"),
        ]
    )

    # Adam adapta los pasos de aprendizaje según los gradientes.
    # La pérdida sparse categorical es para varias clases con etiquetas enteras.
    # Accuracy informa la proporción de predicciones cuya clase coincide con la real.
    modelo.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return modelo


def main():
    x, y, columnas_caracteristicas = cargar_datos()

    # Separa 80% para entrenar y 20% para una evaluación final no usada al entrenar.
    # stratify conserva aproximadamente la proporción de cada emoción en ambos grupos.
    # random_state hace reproducible la selección; cambia el valor para otra partición.
    x_entrenamiento, x_prueba, y_entrenamiento, y_prueba = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # Estandariza cada característica a media 0 y desviación estándar 1.
    # El escalador se ajusta solo con entrenamiento para no filtrar información de prueba.
    escalador = StandardScaler()
    x_entrenamiento = escalador.fit_transform(x_entrenamiento)
    x_prueba = escalador.transform(x_prueba)

    # El tamaño de entrada debe coincidir con la cantidad de características del CSV.
    modelo = crear_modelo(len(columnas_caracteristicas))
    # Muestra la forma de salida y el número de parámetros entrenables por capa.
    modelo.summary()

    # Detiene el entrenamiento si val_loss no mejora por 8 épocas consecutivas.
    # restore_best_weights recupera los pesos de la época con menor pérdida de validación.
    parada_temprana = EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True,
    )

    # epochs: máximo de recorridos completos por los datos; EarlyStopping puede detener antes.
    # batch_size: muestras procesadas antes de actualizar los pesos; afecta memoria y aprendizaje.
    # validation_split: reserva el 20% del conjunto de entrenamiento para medir generalización.
    # callbacks: activa la parada temprana; verbose=1 muestra el progreso de cada época.
    modelo.fit(
        x_entrenamiento,
        y_entrenamiento,
        epochs=50,
        batch_size=32,
        validation_split=0.2,
        callbacks=[parada_temprana],
        verbose=1,
    )

    # Evalúa una sola vez con el conjunto de prueba separado desde el inicio.
    perdida, exactitud = modelo.evaluate(x_prueba, y_prueba, verbose=0)
    print(f"\nPérdida en prueba: {perdida:.4f}")
    print(f"Exactitud en prueba: {exactitud:.4f}")


# Ejecuta el entrenamiento solo al lanzar este archivo directamente,
# no cuando se importa desde otro script.
if __name__ == "__main__":
    main()
