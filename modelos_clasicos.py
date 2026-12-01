"""Pipeline compartido para modelos clásicos de clasificación."""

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


def _serializar_json(valor):
    if isinstance(valor, (str, int, float, bool)) or valor is None:
        return valor
    if isinstance(valor, (list, tuple)):
        return [_serializar_json(v) for v in valor]
    if isinstance(valor, dict):
        return {str(k): _serializar_json(v) for k, v in valor.items()}
    if isinstance(valor, np.generic):
        return valor.item()
    return repr(valor)


def parametros_modelo(modelo):
    """Devuelve parámetros serializables para estimadores simples, Pipelines o compuestos."""
    if isinstance(modelo, dict) and "parametros" in modelo:
        return _serializar_json(modelo["parametros"])
    if hasattr(modelo, "get_params"):
        return _serializar_json(modelo.get_params(deep=False))
    return {}


def resolver_rutas_cli(ruta_por_defecto):
    """Permite ejecutar la ruta configurada o pasar ALL/MFCC/LPC/TODOS por CLI."""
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


def ejecutar_pipeline(nombre_modelo, entrenar_modelo, predecir, ruta):
    vectores = {RUTA_CSV_OG: "ALL", RUTA_CSV_MFCC: "MFCC", RUTA_CSV_LPC: "LPC"}
    if ruta not in vectores:
        raise ValueError(f"No se reconoce el archivo de características: {ruta}")
    vector = vectores[ruta]
    nombre = f"{nombre_modelo}_{vector}_{datetime.now().strftime('%Y%m%d')}"
    carpeta = CARPETA_MODELOS / nombre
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


def _entrenar_y_evaluar(ruta, carpeta, nombre, entrenar_modelo, predecir):
    x, y, columnas, actrices = cargar_datos(ruta, incluir_actores=True)
    entrenamiento, validacion, prueba = separar_por_actriz(x, y, actrices)

    escalador = StandardScaler()
    x_entrenamiento = escalador.fit_transform(x[entrenamiento])
    x_validacion = escalador.transform(x[validacion])
    x_prueba = escalador.transform(x[prueba])

    modelo = entrenar_modelo(x_entrenamiento, y[entrenamiento])

    y_entrenamiento_pred = predecir(modelo, x_entrenamiento)
    exactitud_entrenamiento = accuracy_score(y[entrenamiento], y_entrenamiento_pred)

    y_validacion = predecir(modelo, x_validacion)
    exactitud_validacion = accuracy_score(y[validacion], y_validacion)
    macro_f1_validacion = f1_score(
        y[validacion], y_validacion, average="macro", zero_division=0
    )

    print(f"\nExactitud en entrenamiento: {exactitud_entrenamiento:.4f}")
    print(f"Exactitud en validación: {exactitud_validacion:.4f}")

    y_predicha = predecir(modelo, x_prueba)
    exactitud_prueba = accuracy_score(y[prueba], y_predicha)
    macro_f1_prueba = f1_score(
        y[prueba], y_predicha, average="macro", zero_division=0
    )
    print(f"Exactitud en prueba: {exactitud_prueba:.4f}")
    evaluar_clasificacion(
        y[prueba], y_predicha, carpeta / f"{nombre}_matriz_confusion.png"
    )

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
                "exactitud_entrenamiento": exactitud_entrenamiento,
                "exactitud_validacion": exactitud_validacion,
                "macro_f1_validacion": macro_f1_validacion,
                "exactitud_prueba": exactitud_prueba,
                "macro_f1_prueba": macro_f1_prueba,
            },
            archivo,
            ensure_ascii=False,
            indent=2,
        )
    print(f"\nModelo y salida guardados en: {carpeta}")
