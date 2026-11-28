"""Pipeline compartido para modelos clásicos de clasificación."""

# Este módulo define un pipeline compartido para entrenar y evaluar modelos clásicos de clasificación de emociones.
# NOs srive para evitar duplicación de código y mantener consistencia en la carga de datos y evaluación.
# también abre la posibilidad de integrar nuevos modelos clásicos sin modificar el pipeline principal.

import argparse
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
import json
from pathlib import Path
import sys
import traceback

import joblib
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler


from mlp import (
    CLASES,
    RUTA_CSV_OG,
    RUTA_CSV_MFCC,
    RUTA_CSV_LPC,
    SalidaDuplicada,
    cargar_datos,
    evaluar_clasificacion,
    separar_por_actriz,
)


def ejecutar_pipeline(nombre_modelo, entrenar_modelo, predecir):
    # diccionario de rutas a archivos CSV de características
    rutas = {"ALL": RUTA_CSV_OG, "MFCC": RUTA_CSV_MFCC, "LPC": RUTA_CSV_LPC}
    # parser de argumentos para seleccionar el vector de características
    parser = argparse.ArgumentParser(description=f"Entrena y evalúa {nombre_modelo}.")
    # argumento para seleccionar el vector de características a usar
    parser.add_argument("--vector", choices=rutas, default="LPC", help="Conjunto de características (predeterminado: LPC).")
    # parsea el argumento y obtiene el vector de características seleccionado
    vector = parser.parse_args().vector
    # nombre del modelo con vector de características y fecha actual
    nombre = f"{nombre_modelo}_{vector}_{datetime.now().strftime('%Y%m%d')}"
    # crea la carpeta donde se guardarán los resultados del modelo
    carpeta = Path("models") / nombre
    # crea la carpeta si no existe
    carpeta.mkdir(parents=True, exist_ok=True)

    with (carpeta / f"{nombre}_salida.txt").open("w", encoding="utf-8") as archivo:
        with redirect_stdout(SalidaDuplicada(sys.stdout, archivo)), redirect_stderr(
            SalidaDuplicada(sys.stderr, archivo)
        ):
            try:
                _entrenar_y_evaluar(rutas[vector], carpeta, nombre, entrenar_modelo, predecir)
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
    print(f"Exactitud en prueba: {accuracy_score(y[prueba], y_predicha):.4f}")
    # evalúa la clasificación y guarda la matriz de confusión
    evaluar_clasificacion(y[prueba], y_predicha, carpeta / f"{nombre}_matriz_confusion.png")

    # guarda el modelo y el escalador, y escribe los metadatos en un archivo JSON
    joblib.dump(modelo, carpeta / f"{nombre}.pkl")
    joblib.dump(escalador, carpeta / f"{nombre}_escalador.pkl")
    with (carpeta / f"{nombre}_metadatos.json").open("w", encoding="utf-8") as archivo:
        json.dump({"caracteristicas": columnas, "clases": CLASES}, archivo, ensure_ascii=False, indent=2)
    print(f"\nModelo y salida guardados en: {carpeta}")
