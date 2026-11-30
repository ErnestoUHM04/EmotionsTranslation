# USAMOS KERAS PARA CONSTRUIR UNA RED NEURONAL MULTICAPA (MLP)
# Este modelo clasifica las características numéricas de cada audio en una emoción.

from datetime import datetime
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import random
import sys
import traceback

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from keras import Sequential
from keras.callbacks import EarlyStopping
from keras.layers import Dense, Dropout, Input
from keras.optimizers import Adam
from keras.regularizers import l2
from keras.utils import set_random_seed
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
import joblib
import json

import tensorflow as tf

# Mantén SEMILLA_DIVISION fija para comparar arquitecturas sobre las mismas
# actrices. Cambia SEMILLA_MODELO únicamente para evaluar inicializaciones.
SEMILLA_DIVISION = 42
SEMILLA_MODELO = 42
TASA_APRENDIZAJE = 5e-4
REGULARIZACION_L2 = 1e-4

random.seed(SEMILLA_MODELO)
np.random.seed(SEMILLA_MODELO)
set_random_seed(SEMILLA_MODELO)

gpus = tf.config.list_physical_devices("GPU")
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

# RUTA AL CSV GENERADO POR Caracteristicas.py.
# CAMBIAR ESTAS RUTAS PARA TRABAJAR CON LOS AUDIOS DE PRUEBA
#RUTA_CSV_OG = "caracteristicas_ravdess.csv"
RUTA_CSV_OG = "caracteristicas_prueba.csv"
#RUTA_CSV_MFCC = "caracteristicas_ravdess_mfcc.csv"
RUTA_CSV_MFCC = "caracteristicas_prueba_mfcc.csv"
#RUTA_CSV_LPC = "caracteristicas_ravdess_lpc.csv"
RUTA_CSV_LPC = "caracteristicas_prueba_lpc.csv"


# Nombre de la columna que contiene la clase correcta de cada audio.
ETIQUETA = "emocion"

# Orden fijo para convertir cada emoción a un entero (0, 1, 2 o 3).
CLASES = ["Neutral", "Felicidad", "Tristeza", "Enojo"]

# Estas columnas identifican el audio, pero no son características para aprender.
COLUMNAS_ID = {"archivo", "actor", "emocion_codigo", ETIQUETA}


class SalidaDuplicada:
    def __init__(self, consola, archivo):
        self.consola = consola
        self.archivo = archivo

    def write(self, texto):
        self.consola.write(texto)
        self.archivo.write(texto)
        self.flush()

    def flush(self):
        self.consola.flush()
        self.archivo.flush()

    def isatty(self):
        return self.consola.isatty()


def cargar_datos(ruta_csv=RUTA_CSV_OG, incluir_actores=False): # dejamos cargados por default el CSV original
    """Carga características y etiquetas; opcionalmente devuelve los IDs de actor."""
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

    if incluir_actores:
        if "actor" not in df.columns:
            raise ValueError("El CSV debe incluir la columna 'actor' para separar por actriz.")
        actores = pd.to_numeric(df.loc[datos.index, "actor"], errors="coerce")
        if (
            actores.isna().any()
            or not np.isfinite(actores).all()
            or (actores <= 0).any()
            or (actores % 1 != 0).any()
        ):
            raise ValueError("Cada fila válida debe tener un identificador de actor entero positivo.")
        actores = actores.to_numpy(dtype=np.int64)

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

    if incluir_actores:
        return x, y, columnas_caracteristicas, actores
    return x, y, columnas_caracteristicas


def separar_por_actriz(x, y, actores): # Función para separar los datos por actriz, evitando que la misma actriz aparezca en diferentes conjuntos.
    """Devuelve índices de entrenamiento, validación y prueba sin compartir actrices."""
    if not (len(x) == len(y) == len(actores)):
        raise ValueError("Las características, etiquetas y actrices deben tener igual longitud.")
    if len(np.unique(actores)) < 3:
        raise ValueError("Se necesitan al menos tres actrices para los tres conjuntos.")

    division_prueba = GroupShuffleSplit(
        n_splits=1, test_size=0.2, random_state=SEMILLA_DIVISION
    )
    desarrollo, prueba = next(division_prueba.split(x, y, groups=actores))
    division_validacion = GroupShuffleSplit(
        n_splits=1, test_size=0.2, random_state=SEMILLA_DIVISION
    )
    entrenamiento_relativo, validacion_relativa = next(
        division_validacion.split(x[desarrollo], y[desarrollo], groups=actores[desarrollo])
    )
    entrenamiento = desarrollo[entrenamiento_relativo]
    validacion = desarrollo[validacion_relativa]

    for nombre, indices in (
        ("entrenamiento", entrenamiento),
        ("validación", validacion),
        ("prueba", prueba),
    ):
        faltantes = set(range(len(CLASES))) - set(y[indices])
        if faltantes:
            nombres = [CLASES[indice] for indice in sorted(faltantes)]
            raise ValueError(f"Faltan emociones en {nombre}: {', '.join(nombres)}.")
        print(
            f"{nombre.capitalize()}: {len(indices)} audios, "
            f"actrices {sorted(np.unique(actores[indices]).tolist())}"
        )

    return entrenamiento, validacion, prueba


def crear_modelo(numero_caracteristicas, numero_neuronas_primera_capa=128, numero_neuronas_segunda_capa=64):
    """Construye la MLP; las capas Dense conectan todas las neuronas anteriores."""
    # Input define el número de valores de entrada por audio (p. ej., MFCC, LPC, etc.).
    modelo = Sequential(
        [
            # Capa de entrada que define la forma de los datos de entrada por audio.
            Input(shape=(numero_caracteristicas,)),
            # n neuronas para aprender combinaciones de las características.
            # ReLU introduce no linealidad; aumentar unidades eleva capacidad y costo.
            # La primera capa oculta tiene 128 neuronas; puede ajustarse según la complejidad del problema.
            Dense(
                numero_neuronas_primera_capa,
                activation="relu",
                kernel_regularizer=l2(REGULARIZACION_L2),
            ), # 128
            # Desactiva al azar el 30% de las salidas durante entrenamiento
            # para reducir sobreajuste; no se aplica al evaluar o predecir.
            Dropout(0.3),
            # Segunda capa oculta de 64 neuronas; puede ajustarse la capacidad del modelo.
            Dense(
                numero_neuronas_segunda_capa,
                activation="relu",
                kernel_regularizer=l2(REGULARIZACION_L2),
            ), # 64
            # Tercera capa oculta opcional; se puede agregar si se desea más capacidad.
            #Dropout(0.3), # Desactiva al azar el 30% de las salidas de la tercera capa durante entrenamiento
            # POR AHORA CON 32 NEURONAS EN LA TERCERA CAPA OCULTA.    <------ CAMBIAR PARA VER QUE PASA
            #Dense(32, activation="relu"), # 32
            # Una salida por emoción. Softmax produce probabilidades que suman 1.
            Dense(len(CLASES), activation="softmax"),
        ]
    )

    # Adam adapta los pasos de aprendizaje según los gradientes.
    # La pérdida sparse categorical es para varias clases con etiquetas enteras.
    # Accuracy informa la proporción de predicciones cuya clase coincide con la real.
    modelo.compile(
        # La tasa menor reduce oscilaciones y ayuda a que una emoción no domine temprano.
        optimizer=Adam(learning_rate=TASA_APRENDIZAJE),
        loss="sparse_categorical_crossentropy", # este se usa porque las etiquetas son enteros y no one-hot
        # loss = "categorical_crossentropy" # se usaría si las etiquetas fueran one-hot en lugar de enteros
        metrics=["accuracy"] # accuracy mide la proporción de predicciones correctas.
        # aquí se podrían agregar más métricas si se desea evaluar otros aspectos del modelo:
        # por ejemplo: precision, recall, f1-score, etc.
    )

    return modelo

 # Función para evaluar la clasificación del modelo y generar la matriz de confusión.
def evaluar_clasificacion(y_real, y_predicha, ruta_figura):
    """Imprime métricas por clase y guarda la matriz de confusión de prueba."""
    etiquetas = np.arange(len(CLASES))
    matriz = confusion_matrix(y_real, y_predicha, labels=etiquetas)

    print("\nMATRIZ DE CONFUSIÓN (filas: emoción real; columnas: predicción)")
    print(pd.DataFrame(matriz, index=CLASES, columns=CLASES).to_string())
    print("\nREPORTE DE CLASIFICACIÓN EN PRUEBA")
    print(classification_report(
        y_real,
        y_predicha,
        labels=etiquetas,
        target_names=CLASES,
        digits=4,
        zero_division=0,
    ))

    clases_sin_predicciones = [
        CLASES[indice] for indice in etiquetas if not np.any(y_predicha == indice)
    ]
    if clases_sin_predicciones:
        print(
            "Aviso: la precisión no está definida para las clases sin predicciones "
            f"({', '.join(clases_sin_predicciones)}); se muestra como 0."
        )
    # Genera y guarda la figura de la matriz de confusión.
    figura, eje = plt.subplots(figsize=(8, 6))
    visualizacion = ConfusionMatrixDisplay(confusion_matrix=matriz, display_labels=CLASES)
    visualizacion.plot(ax=eje, cmap="Blues", colorbar=True, values_format="d")
    eje.set_title("Matriz de confusión - conjunto de prueba")
    eje.set_xlabel("Emoción predicha")
    eje.set_ylabel("Emoción real")
    figura.tight_layout()
    try:
        figura.savefig(ruta_figura, dpi=150, bbox_inches="tight")
    finally:
        plt.close(figura)
    print(f"Figura de la matriz de confusión guardada en: {ruta_figura}")


def main():
    ruta = RUTA_CSV_LPC # esto se define para guardar luego el modelo entrenado
    nombre_modelo = "MLP"
    if ruta == RUTA_CSV_OG:
        vector_caracteristicas = "ALL"
    elif ruta == RUTA_CSV_MFCC:
        vector_caracteristicas = "MFCC"
    elif ruta == RUTA_CSV_LPC:
        vector_caracteristicas = "LPC"
    else:
        raise ValueError(f"No se reconoce el archivo de características: {ruta}")

    nombre_completo_modelo = f"{nombre_modelo}_{vector_caracteristicas}_{datetime.now().strftime('%Y%m%d')}"
    # CAMBIAR ESTE PATH PARA LAS PRUEBAS CON ACTRICES DE HABLA HISPANA
    carpeta_modelo = Path("models_prueba") / nombre_completo_modelo
    carpeta_modelo.mkdir(parents=True, exist_ok=True)

    with (carpeta_modelo / f"{nombre_completo_modelo}_salida.txt").open(
        "w", encoding="utf-8"
    ) as archivo:
        with redirect_stdout(SalidaDuplicada(sys.stdout, archivo)), redirect_stderr(
            SalidaDuplicada(sys.stderr, archivo)
        ):
            try:
                entrenar_y_guardar(ruta, carpeta_modelo, nombre_completo_modelo)
            except Exception:
                traceback.print_exc(file=archivo)
                raise


def entrenar_y_guardar(ruta, carpeta_modelo, nombre_completo_modelo):
    print(f"Semilla de división: {SEMILLA_DIVISION}")
    print(f"Semilla del modelo: {SEMILLA_MODELO}")
    x, y, columnas_caracteristicas, actores = cargar_datos(ruta_csv=ruta, incluir_actores=True)
    # x - guarda las características de los audios
    # y - guarda las emociones correspondientes
    # columnas_caracteristicas - nombres de las columnas de características
    # actores - índices de las actrices correspondientes a cada audio

    # Los porcentajes se aplican a actrices, no a audios, y se redondean.
    entrenamiento, validacion, prueba = separar_por_actriz(x, y, actores)
    # entrenamiento - guarda los índices de las actrices de entrenamiento
    # validación - guarda los índices de las actrices de validación
    # prueba - guarda los índices de las actrices de prueba
    x_entrenamiento, y_entrenamiento = x[entrenamiento], y[entrenamiento]
    x_validacion, y_validacion = x[validacion], y[validacion]
    x_prueba, y_prueba = x[prueba], y[prueba]

    # Estandariza cada característica a media 0 y desviación estándar 1.
    # El escalador se ajusta solo con entrenamiento para no filtrar información de prueba.
    escalador = StandardScaler()
    x_entrenamiento = escalador.fit_transform(x_entrenamiento)
    x_validacion = escalador.transform(x_validacion)
    x_prueba = escalador.transform(x_prueba)

    # El tamaño de entrada debe coincidir con la cantidad de características del CSV.
    modelo = crear_modelo(len(columnas_caracteristicas))
    # Muestra la forma de salida y el número de parámetros entrenables por capa.
    modelo.summary()

    # Detiene el entrenamiento si val_loss no mejora por 8 épocas consecutivas.
    # restore_best_weights recupera los pesos de la época con menor pérdida de validación.
    parada_temprana = EarlyStopping(
        monitor="val_loss", # Monitorea la pérdida de validación para activar la parada temprana.
        patience=8, # Número de épocas sin mejora antes de detener el entrenamiento.
        restore_best_weights=True, # Recupera los pesos de la época con menor pérdida de validación.
    )

    # epochs: máximo de recorridos completos por los datos; EarlyStopping puede detener antes.
    # batch_size: muestras procesadas antes de actualizar los pesos; afecta memoria y aprendizaje.
    # validation_data: evalúa con actrices distintas a las de entrenamiento.
    # callbacks: activa la parada temprana; verbose=1 muestra el progreso de cada época.
    modelo.fit(
        x_entrenamiento,
        y_entrenamiento,
        epochs=50, # Máximo de recorridos completos por los datos; EarlyStopping puede detener antes.
        batch_size=32, # Muestras procesadas antes de actualizar los pesos; afecta memoria y aprendizaje.
        validation_data=(x_validacion, y_validacion), # Conjunto de validación separado para medir generalización.
        callbacks=[parada_temprana], # Activa la parada temprana durante el entrenamiento.
        verbose=1, # Muestra el progreso de cada época durante el entrenamiento. 0 para silencio completo.
    )

    # Evalúa una sola vez con el conjunto de prueba separado desde el inicio.
    perdida, exactitud = modelo.evaluate(x_prueba, y_prueba, verbose=0)
    print(f"\nPérdida en prueba: {perdida:.4f}")
    print(f"Exactitud en prueba: {exactitud:.4f}")

    probabilidades = modelo.predict(x_prueba, verbose=0)
    y_predicha = np.argmax(probabilidades, axis=1)
    evaluar_clasificacion(
        y_prueba,
        y_predicha,
        carpeta_modelo / f"{nombre_completo_modelo}_matriz_confusion.png",
    )

    # Finalmente hay que guaradar el modelo entrenado para poder reutilizarlo sin necesidad de reentrenar.
    modelo.save(carpeta_modelo / f"{nombre_completo_modelo}.keras") # Guarda el modelo completo en un archivo keras, reutilizable por Keras.
    modelo.save(carpeta_modelo / f"{nombre_completo_modelo}.h5") # Formato heredado para compatibilidad.
    joblib.dump(escalador, carpeta_modelo / f"{nombre_completo_modelo}_escalador.pkl") # Guarda el escalador para estandarizar nuevas muestras de la misma manera.
    # Finalmente, guardamos los metadatos del modelo en un archivo JSON. para poder reutilizar la información sobre las características y clases del modelo.
    with (carpeta_modelo / f"{nombre_completo_modelo}_metadatos.json").open("w", encoding="utf-8") as archivo:
        json.dump(
            {
                "caracteristicas": columnas_caracteristicas,
                "clases": CLASES,
                "semilla_division": SEMILLA_DIVISION,
                "semilla_modelo": SEMILLA_MODELO,
                "tasa_aprendizaje": TASA_APRENDIZAJE,
                "regularizacion_l2": REGULARIZACION_L2,
            },
            archivo,
            ensure_ascii=False,
            indent=2,
        )
    print(f"\nModelo y salida guardados en: {carpeta_modelo}")


# Ejecuta el entrenamiento solo al lanzar este archivo directamente,
# no cuando se importa desde otro script.
if __name__ == "__main__":
    main()
