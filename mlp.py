# USAMOS KERAS PARA CONSTRUIR UNA RED NEURONAL MULTICAPA (MLP) REGULARIZADA CON CONEXIÓN RESIDUAL
# Clasifica características acústicas invariantes por enunciado en cuatro emociones sin sobreajuste.

from datetime import datetime
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import json
import random
import sys
import traceback

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from keras import Model
from keras.callbacks import EarlyStopping, ReduceLROnPlateau
from keras.layers import (
    Activation,
    Add,
    BatchNormalization,
    Dense,
    Dropout,
    GaussianNoise,
    Input,
)
from keras.optimizers import Adam
from keras.regularizers import l2
from keras.utils import set_random_seed
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
import tensorflow as tf

# Semilla fija de división para evaluar exactamente sobre las mismas actrices en todos los modelos.
SEMILLA_DIVISION = 42
SEMILLA_MODELO = 42
TASA_APRENDIZAJE = 8e-4
REGULARIZACION_L2_OCULTA = 4e-2
REGULARIZACION_L2_SKIP = 6e-2
EPOCAS_MAXIMAS = 85
TAMANO_LOTE = 24

random.seed(SEMILLA_MODELO)
np.random.seed(SEMILLA_MODELO)
set_random_seed(SEMILLA_MODELO)

gpus = tf.config.list_physical_devices("GPU")
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

# Rutas de los vectores de características para habla hispana (audio_espanol)
RUTA_CSV_OG = "caracteristicas_prueba.csv"
RUTA_CSV_MFCC = "caracteristicas_prueba_mfcc.csv"
RUTA_CSV_LPC = "caracteristicas_prueba_lpc.csv"

ETIQUETA = "emocion"
CLASES = ["Neutral", "Felicidad", "Tristeza", "Enojo"]
COLUMNAS_ID = {"archivo", "actor", "emocion_codigo", ETIQUETA}


class SalidaDuplicada:
    def __init__(self, consola, archivo):
        self.consola = consola
        self.archivo = archivo

    def write(self, texto):
        self.consola.write(texto)
        if not self.archivo.closed:
            self.archivo.write(texto)
        self.flush()

    def flush(self):
        self.consola.flush()
        if not self.archivo.closed:
            self.archivo.flush()

    def isatty(self):
        return self.consola.isatty()


def cargar_datos(ruta_csv=RUTA_CSV_OG, incluir_actores=False):
    """Carga características y etiquetas; opcionalmente devuelve los IDs de actriz."""
    df = pd.read_csv(ruta_csv)

    if ETIQUETA not in df.columns:
        raise ValueError(f"El CSV debe incluir la columna '{ETIQUETA}'.")

    columnas_caracteristicas = [
        columna
        for columna in df.select_dtypes(include=np.number).columns
        if columna not in COLUMNAS_ID
    ]

    if not columnas_caracteristicas:
        raise ValueError("El CSV no contiene características numéricas.")

    desconocidas = set(df[ETIQUETA].dropna().unique()) - set(CLASES)
    if desconocidas:
        raise ValueError(f"Se encontraron emociones no reconocidas: {desconocidas}")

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

    etiquetas_presentes = set(datos[ETIQUETA].unique())
    clases_faltantes = set(CLASES) - etiquetas_presentes
    if clases_faltantes:
        raise ValueError(f"Faltan ejemplos de estas emociones: {clases_faltantes}")

    x = datos[columnas_caracteristicas].to_numpy(dtype=np.float32)
    y = datos[ETIQUETA].map({clase: indice for indice, clase in enumerate(CLASES)})
    y = y.to_numpy(dtype=np.int32)

    if incluir_actores:
        return x, y, columnas_caracteristicas, actores
    return x, y, columnas_caracteristicas


def separar_por_actriz(x, y, actores):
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


def crear_modelo(numero_caracteristicas, neuronas_ocultas=36):
    """Construye una MLP compacta con ruido gaussiano, L2 fuerte, Dropout y atajo lineal."""
    entrada = Input(shape=(numero_caracteristicas,))
    x = GaussianNoise(0.25)(entrada)

    rama_oculta = Dropout(0.35)(x)
    rama_oculta = Dense(
        neuronas_ocultas,
        activation="elu",
        kernel_regularizer=l2(REGULARIZACION_L2_OCULTA),
    )(rama_oculta)
    rama_oculta = BatchNormalization()(rama_oculta)
    rama_oculta = Dropout(0.50)(rama_oculta)
    logits_ocultos = Dense(
        len(CLASES),
        kernel_regularizer=l2(REGULARIZACION_L2_OCULTA),
    )(rama_oculta)

    rama_lineal = Dropout(0.40)(x)
    logits_lineales = Dense(
        len(CLASES),
        kernel_regularizer=l2(REGULARIZACION_L2_SKIP),
    )(rama_lineal)

    salida = Activation("softmax")(Add()([logits_ocultos, logits_lineales]))
    modelo = Model(inputs=entrada, outputs=salida)

    modelo.compile(
        optimizer=Adam(learning_rate=TASA_APRENDIZAJE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy", "sparse_categorical_crossentropy"],
    )
    return modelo


def evaluar_clasificacion(y_real, y_predicha, ruta_figura):
    """Imprime métricas por clase y guarda la matriz de confusión de prueba."""
    etiquetas = np.arange(len(CLASES))
    matriz = confusion_matrix(y_real, y_predicha, labels=etiquetas)

    print("\nMATRIZ DE CONFUSIÓN (filas: emoción real; columnas: predicción)")
    print(pd.DataFrame(matriz, index=CLASES, columns=CLASES).to_string())
    print("\nREPORTE DE CLASIFICACIÓN EN PRUEBA")
    print(
        classification_report(
            y_real,
            y_predicha,
            labels=etiquetas,
            target_names=CLASES,
            digits=4,
            zero_division=0,
        )
    )

    clases_sin_predicciones = [
        CLASES[indice] for indice in etiquetas if not np.any(y_predicha == indice)
    ]
    if clases_sin_predicciones:
        print(
            "Aviso: la precisión no está definida para las clases sin predicciones "
            f"({', '.join(clases_sin_predicciones)}); se muestra como 0."
        )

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


def _resolver_rutas(ruta_por_defecto):
    mapa = {
        "ALL": [RUTA_CSV_OG],
        "MFCC": [RUTA_CSV_MFCC],
        "LPC": [RUTA_CSV_LPC],
        "TODOS": [RUTA_CSV_OG, RUTA_CSV_MFCC, RUTA_CSV_LPC],
    }
    if len(sys.argv) > 1:
        clave = sys.argv[1].strip().upper()
        if clave not in mapa:
            raise ValueError(
                f"Argumento no válido '{sys.argv[1]}'. Usa ALL, MFCC, LPC o TODOS."
            )
        return mapa[clave]
    return [ruta_por_defecto]


def main():
    ruta_por_defecto = RUTA_CSV_OG
    nombres_vectores = {
        RUTA_CSV_OG: "ALL",
        RUTA_CSV_MFCC: "MFCC",
        RUTA_CSV_LPC: "LPC",
    }

    for ruta in _resolver_rutas(ruta_por_defecto):
        if ruta not in nombres_vectores:
            raise ValueError(f"No se reconoce el archivo de características: {ruta}")
        vector_caracteristicas = nombres_vectores[ruta]
        nombre_completo_modelo = (
            f"MLP_{vector_caracteristicas}_{datetime.now().strftime('%Y%m%d')}"
        )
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
    random.seed(SEMILLA_MODELO)
    np.random.seed(SEMILLA_MODELO)
    set_random_seed(SEMILLA_MODELO)

    print(f"Semilla de división: {SEMILLA_DIVISION}")
    print(f"Semilla del modelo: {SEMILLA_MODELO}")
    x, y, columnas_caracteristicas, actores = cargar_datos(
        ruta_csv=ruta, incluir_actores=True
    )

    entrenamiento, validacion, prueba = separar_por_actriz(x, y, actores)
    x_entrenamiento, y_entrenamiento = x[entrenamiento], y[entrenamiento]
    x_validacion, y_validacion = x[validacion], y[validacion]
    x_prueba, y_prueba = x[prueba], y[prueba]

    escalador = StandardScaler()
    x_entrenamiento = escalador.fit_transform(x_entrenamiento)
    x_validacion = escalador.transform(x_validacion)
    x_prueba = escalador.transform(x_prueba)

    modelo = crear_modelo(len(columnas_caracteristicas))
    modelo.summary()

    # Monitorea entropía cruzada pura en validación (sin distorsión del término L2)
    parada_temprana = EarlyStopping(
        monitor="val_sparse_categorical_crossentropy",
        mode="min",
        patience=15,
        start_from_epoch=12,
        restore_best_weights=True,
    )
    ajuste_tasa = ReduceLROnPlateau(
        monitor="val_sparse_categorical_crossentropy",
        mode="min",
        factor=0.5,
        patience=6,
        min_lr=1e-4,
        verbose=1,
    )

    modelo.fit(
        x_entrenamiento,
        y_entrenamiento,
        epochs=EPOCAS_MAXIMAS,
        batch_size=TAMANO_LOTE,
        validation_data=(x_validacion, y_validacion),
        callbacks=[parada_temprana, ajuste_tasa],
        verbose=1,
    )

    _, exactitud_entrenamiento, ce_entrenamiento = modelo.evaluate(
        x_entrenamiento, y_entrenamiento, verbose=0
    )
    _, exactitud_validacion, ce_validacion = modelo.evaluate(
        x_validacion, y_validacion, verbose=0
    )
    _, exactitud_prueba, ce_prueba = modelo.evaluate(x_prueba, y_prueba, verbose=0)

    print(f"\nExactitud en entrenamiento: {exactitud_entrenamiento:.4f} (CE={ce_entrenamiento:.4f})")
    print(f"Exactitud en validación: {exactitud_validacion:.4f} (CE={ce_validacion:.4f})")
    print(f"Pérdida en prueba: {ce_prueba:.4f}")
    print(f"Exactitud en prueba: {exactitud_prueba:.4f}")

    probabilidades_val = modelo.predict(x_validacion, verbose=0)
    y_val_pred = np.argmax(probabilidades_val, axis=1)
    macro_f1_val = f1_score(y_validacion, y_val_pred, average="macro", zero_division=0)

    probabilidades = modelo.predict(x_prueba, verbose=0)
    y_predicha = np.argmax(probabilidades, axis=1)
    macro_f1_prueba = f1_score(y_prueba, y_predicha, average="macro", zero_division=0)
    evaluar_clasificacion(
        y_prueba,
        y_predicha,
        carpeta_modelo / f"{nombre_completo_modelo}_matriz_confusion.png",
    )

    modelo.save(carpeta_modelo / f"{nombre_completo_modelo}.keras")
    modelo.save(carpeta_modelo / f"{nombre_completo_modelo}.h5")
    joblib.dump(escalador, carpeta_modelo / f"{nombre_completo_modelo}_escalador.pkl")
    with (carpeta_modelo / f"{nombre_completo_modelo}_metadatos.json").open(
        "w", encoding="utf-8"
    ) as archivo:
        json.dump(
            {
                "caracteristicas": columnas_caracteristicas,
                "clases": CLASES,
                "vector": Path(ruta).name,
                "semilla_division": SEMILLA_DIVISION,
                "semilla_modelo": SEMILLA_MODELO,
                "tasa_aprendizaje": TASA_APRENDIZAJE,
                "regularizacion_l2_oculta": REGULARIZACION_L2_OCULTA,
                "regularizacion_l2_skip": REGULARIZACION_L2_SKIP,
                "actrices_entrenamiento": sorted(
                    np.unique(actores[entrenamiento]).tolist()
                ),
                "actrices_validacion": sorted(
                    np.unique(actores[validacion]).tolist()
                ),
                "actrices_prueba": sorted(
                    np.unique(actores[prueba]).tolist()
                ),
                "exactitud_entrenamiento": float(exactitud_entrenamiento),
                "exactitud_validacion": float(exactitud_validacion),
                "macro_f1_validacion": float(macro_f1_val),
                "exactitud_prueba": float(exactitud_prueba),
                "macro_f1_prueba": float(macro_f1_prueba),
                "entropia_cruzada_prueba": float(ce_prueba),
            },
            archivo,
            ensure_ascii=False,
            indent=2,
        )
    print(f"\nModelo y salida guardados en: {carpeta_modelo}")


if __name__ == "__main__":
    main()
