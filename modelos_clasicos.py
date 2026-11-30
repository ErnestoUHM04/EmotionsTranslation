"""Pipeline compartido para modelos clásicos de clasificación."""

# Este módulo define un pipeline compartido para entrenar y evaluar modelos clásicos de clasificación de emociones.
# NOs srive para evitar duplicación de código y mantener consistencia en la carga de datos y evaluación.
# también abre la posibilidad de integrar nuevos modelos clásicos sin modificar el pipeline principal.

from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
import json
from pathlib import Path
import sys
import traceback

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler


from mlp import (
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


def parametros_modelo(modelo):
    """Devuelve parámetros serializables para estimadores simples o compuestos."""
    if hasattr(modelo, "get_params"):
        return modelo.get_params()
    if isinstance(modelo, dict) and "parametros" in modelo:
        return modelo["parametros"]
    return {}


def ejecutar_pipeline(nombre_modelo, entrenar_modelo, predecir, ruta):
    # La ruta elegida determina el nombre de la carpeta de resultados.
    vectores = {RUTA_CSV_OG: "ALL", RUTA_CSV_MFCC: "MFCC", RUTA_CSV_LPC: "LPC"}
    if ruta not in vectores:
        raise ValueError(f"No se reconoce el archivo de características: {ruta}")
    vector = vectores[ruta]
    # nombre del modelo con vector de características y fecha actual
    nombre = f"{nombre_modelo}_{vector}_{datetime.now().strftime('%Y%m%d')}"
    # crea la carpeta donde se guardarán los resultados del modelo
    # mover el PATH para habla hispana
    carpeta = Path("models_prueba") / nombre
    # crea la carpeta si no existe
    carpeta.mkdir(parents=True, exist_ok=True)

    with (carpeta / f"{nombre}_salida.txt").open("w", encoding="utf-8") as archivo:
        with redirect_stdout(SalidaDuplicada(sys.stdout, archivo)), redirect_stderr(
            SalidaDuplicada(sys.stderr, archivo)
        ):
            try:
                _entrenar_y_evaluar(ruta, carpeta, nombre, entrenar_modelo, predecir)
            except Exception:
                traceback.print_exc(file=archivo)
                raise

# esta función es casi igual a la vista en mlp.py, pero adaptada para modelos clásicos
# esta generalizada para cualquier modelo clásico que siga la interfaz de entrenar y predecir
def _entrenar_y_evaluar(ruta, carpeta, nombre, entrenar_modelo, predecir):
    # carga los datos desde el archivo CSV
    x, y, columnas, actrices = cargar_datos(ruta, incluir_actores=True)
    # separa los datos por actriz en entrenamiento, validación y prueba
    entrenamiento, validacion, prueba = separar_por_actriz(x, y, actrices)

    # normaliza los datos usando StandardScaler
    escalador = StandardScaler()
    x_entrenamiento = escalador.fit_transform(x[entrenamiento])
    x_validacion = escalador.transform(x[validacion])
    x_prueba = escalador.transform(x[prueba])

    # entrena el modelo con los datos de entrenamiento
    modelo = entrenar_modelo(x_entrenamiento, y[entrenamiento])
    # predice y evalúa en el conjunto de validación
    y_validacion = predecir(modelo, x_validacion)
    print(f"\nExactitud en validación: {accuracy_score(y[validacion], y_validacion):.4f}")

    # predice y evalúa en el conjunto de prueba
    y_predicha = predecir(modelo, x_prueba)
    exactitud_prueba = accuracy_score(y[prueba], y_predicha)
    macro_f1_prueba = f1_score(
        y[prueba], y_predicha, average="macro", zero_division=0
    )
    print(f"Exactitud en prueba: {exactitud_prueba:.4f}")
    # evalúa la clasificación y guarda la matriz de confusión
    evaluar_clasificacion(y[prueba], y_predicha, carpeta / f"{nombre}_matriz_confusion.png")

    # guarda el modelo y el escalador, y escribe los metadatos en un archivo JSON
    joblib.dump(modelo, carpeta / f"{nombre}.pkl")
    joblib.dump(escalador, carpeta / f"{nombre}_escalador.pkl")
    with (carpeta / f"{nombre}_metadatos.json").open("w", encoding="utf-8") as archivo:
        json.dump(
            {
                "caracteristicas": columnas,
                "clases": CLASES,
                "vector": Path(ruta).name,
                "semilla_division": SEMILLA_DIVISION,
                "parametros_modelo": parametros_modelo(modelo),
                "actrices_entrenamiento": sorted(
                    np.unique(actrices[entrenamiento]).tolist()
                ),
                "actrices_validacion": sorted(
                    np.unique(actrices[validacion]).tolist()
                ),
                "actrices_prueba": sorted(
                    np.unique(actrices[prueba]).tolist()
                ),
                "exactitud_validacion": accuracy_score(
                    y[validacion], y_validacion
                ),
                "macro_f1_validacion": f1_score(
                    y[validacion],
                    y_validacion,
                    average="macro",
                    zero_division=0,
                ),
                "exactitud_prueba": exactitud_prueba,
                "macro_f1_prueba": macro_f1_prueba,
            },
            archivo,
            ensure_ascii=False,
            indent=2,
        )
    print(f"\nModelo y salida guardados en: {carpeta}")
