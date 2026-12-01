# USAMOS KERAS PARA CONSTRUIR UNA RED CONVOLUCIONAL 1D (CNN) RESIDUAL Y REGULARIZADA
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from pathlib import Path
import json
import random
import sys
import traceback

import joblib
import numpy as np
from keras import Model
from keras.callbacks import EarlyStopping, ReduceLROnPlateau
from keras.layers import (
    Activation,
    Add,
    AveragePooling1D,
    BatchNormalization,
    Conv1D,
    Dense,
    Dropout,
    Flatten,
    GaussianNoise,
    Input,
    SpatialDropout1D,
)
from keras.optimizers import Adam
from keras.regularizers import l2
from keras.utils import set_random_seed
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from mlp import (
    CARPETA_MODELOS,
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

SEMILLAS_MODELO_CNN = {
    RUTA_CSV_MFCC: 42,
    RUTA_CSV_LPC: 42,
    RUTA_CSV_OG: 42,
}
TASA_APRENDIZAJE_CNN = 8e-4
REGULARIZACION_L2_CONV = 3e-2
REGULARIZACION_L2_SKIP = 6e-2
EPOCAS_MAXIMAS_CNN = 85
TAMANO_LOTE_CNN = 24


def crear_modelo(numero_caracteristicas):
    """Construye una CNN 1D compacta con rama convolucional local y atajo posicional."""
    if numero_caracteristicas < 8:
        raise ValueError("La CNN requiere al menos 8 características por audio.")

    entrada = Input(shape=(numero_caracteristicas, 1))
    x = GaussianNoise(0.25)(entrada)

    conv = Conv1D(
        16,
        5,
        padding="same",
        activation="elu",
        kernel_regularizer=l2(REGULARIZACION_L2_CONV),
    )(x)
    conv = BatchNormalization()(conv)
    conv = AveragePooling1D(pool_size=2)(conv)
    conv = SpatialDropout1D(0.30)(conv)

    conv = Conv1D(
        24,
        3,
        padding="same",
        activation="elu",
        kernel_regularizer=l2(REGULARIZACION_L2_CONV),
    )(conv)
    conv = BatchNormalization()(conv)
    conv = AveragePooling1D(pool_size=2)(conv)

    plana = Flatten()(conv)
    plana = Dropout(0.50)(plana)
    plana = Dense(
        20,
        activation="elu",
        kernel_regularizer=l2(REGULARIZACION_L2_CONV),
    )(plana)
    plana = Dropout(0.35)(plana)
    logits_conv = Dense(
        len(CLASES),
        kernel_regularizer=l2(REGULARIZACION_L2_CONV),
    )(plana)

    # Atajo posicional que conserva escalares prosódicos puntuales sin difuminado por pooling
    atajo = Flatten()(x)
    atajo = Dropout(0.45)(atajo)
    logits_atajo = Dense(
        len(CLASES),
        kernel_regularizer=l2(REGULARIZACION_L2_SKIP),
    )(atajo)

    salida = Activation("softmax")(Add()([logits_conv, logits_atajo]))
    cnn = Model(inputs=entrada, outputs=salida)

    cnn.compile(
        optimizer=Adam(learning_rate=TASA_APRENDIZAJE_CNN),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy", "sparse_categorical_crossentropy"],
    )
    return cnn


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
    """Carga las características, entrena la CNN 1D y evalúa los audios de prueba."""
    ruta_por_defecto = RUTA_CSV_OG
    nombres_vectores = {
        RUTA_CSV_OG: "ALL",
        RUTA_CSV_MFCC: "MFCC",
        RUTA_CSV_LPC: "LPC",
    }

    for ruta in _resolver_rutas(ruta_por_defecto):
        if ruta not in nombres_vectores:
            raise ValueError(f"No se reconoce el archivo de características: {ruta}")

        nombre = f"CNN_{nombres_vectores[ruta]}_{datetime.now().strftime('%Y%m%d')}"
        carpeta = CARPETA_MODELOS / nombre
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

    escalador = StandardScaler()
    x_entrenamiento = escalador.fit_transform(x_entrenamiento)
    x_validacion = escalador.transform(x_validacion)
    x_prueba = escalador.transform(x_prueba)

    x_entrenamiento = x_entrenamiento[..., None]
    x_validacion = x_validacion[..., None]
    x_prueba = x_prueba[..., None]

    cnn = crear_modelo(len(columnas_caracteristicas))
    cnn.summary()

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

    cnn.fit(
        x_entrenamiento,
        y_entrenamiento,
        epochs=EPOCAS_MAXIMAS_CNN,
        batch_size=TAMANO_LOTE_CNN,
        validation_data=(x_validacion, y_validacion),
        callbacks=[parada_temprana, ajuste_tasa],
        verbose=1,
    )

    _, exactitud_entrenamiento, ce_entrenamiento = cnn.evaluate(
        x_entrenamiento, y_entrenamiento, verbose=0
    )
    _, exactitud_validacion, ce_validacion = cnn.evaluate(
        x_validacion, y_validacion, verbose=0
    )
    _, exactitud_prueba, ce_prueba = cnn.evaluate(x_prueba, y_prueba, verbose=0)

    print(f"\nExactitud en entrenamiento: {exactitud_entrenamiento:.4f} (CE={ce_entrenamiento:.4f})")
    print(f"Exactitud en validación: {exactitud_validacion:.4f} (CE={ce_validacion:.4f})")
    print(f"Pérdida en prueba: {ce_prueba:.4f}")
    print(f"Exactitud en prueba: {exactitud_prueba:.4f}")

    probabilidades_val = cnn.predict(x_validacion, verbose=0)
    y_val_pred = np.argmax(probabilidades_val, axis=1)
    macro_f1_val = f1_score(y_validacion, y_val_pred, average="macro", zero_division=0)

    probabilidades = cnn.predict(x_prueba, verbose=0)
    y_predicha = np.argmax(probabilidades, axis=1)
    macro_f1_prueba = f1_score(y_prueba, y_predicha, average="macro", zero_division=0)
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
                "regularizacion_l2_conv": REGULARIZACION_L2_CONV,
                "regularizacion_l2_skip": REGULARIZACION_L2_SKIP,
                "epocas_maximas": EPOCAS_MAXIMAS_CNN,
                "tamano_lote": TAMANO_LOTE_CNN,
                "arquitectura": [
                    "GaussianNoise(0.25)",
                    "Conv1D(16, kernel=5, padding=same, ELU, L2)",
                    "BatchNormalization + AveragePooling1D(2) + SpatialDropout1D(0.30)",
                    "Conv1D(24, kernel=3, padding=same, ELU, L2)",
                    "BatchNormalization + AveragePooling1D(2)",
                    f"Flatten + Dropout(0.50) + Dense(20, ELU, L2) + Dropout(0.35) + Dense({len(CLASES)})",
                    "Residual Linear Skip + Softmax",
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
    print(f"\nModelo y salida guardados en: {carpeta}")


if __name__ == "__main__":
    main()
