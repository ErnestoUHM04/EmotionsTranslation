"""Configuración compartida del experimento activo.

Cambia EXPERIMENTO aquí y todos los scripts (Base.py, Caracteristicas.py,
Vectores.py, mlp.py, cnn.py, knn.py y gmm.py) usan el mismo corpus, las mismas
emociones, los mismos CSV y la misma carpeta de modelos.

Orden de ejecución:
    python Caracteristicas.py
    python Vectores.py
    python mlp.py TODOS   (igual con cnn.py, knn.py y gmm.py)
    python Base.py        (estadísticas del corpus y comparación de modelos)

Cada corpus se entrena, valida y prueba únicamente con sus propias actrices.
"""

from pathlib import Path

# ============================================================
# EXPERIMENTO ACTIVO
#   "RAVDESS_8" -> RAVDESS (12 actrices), 8 emociones
#   "RAVDESS_4" -> RAVDESS (12 actrices), 4 emociones (experimento original)
#   "ESPANOL_8" -> audio_espanol (17 actrices), 8 emociones
#   "ESPANOL_4" -> audio_espanol, 4 emociones (experimento original)
# ============================================================
EXPERIMENTO = "ESPANOL_8"

# Códigos al estilo RAVDESS, compartidos por ambos corpus.
EMOCIONES_8 = {
    "01": "Neutral",
    "02": "Calma",
    "03": "Felicidad",
    "04": "Tristeza",
    "05": "Enojo",
    "06": "Miedo",
    "07": "Asco",
    "08": "Sorpresa",
}

# Clave de emoción en los nombres de archivo en español -> código.
CLAVES_ESPANOL = {
    "NEUTRALIDAD": "01",
    "CALMA": "02",
    "FELICIDAD": "03",
    "TRISTEZA": "04",
    "ENOJO": "05",
    "MIEDO": "06",
    "ASCO": "07",
    "SORPRESA": "08",
}

_EXPERIMENTOS = {
    "RAVDESS_8": {
        "fuente": "RAVDESS",
        "codigos": ("01", "02", "03", "04", "05", "06", "07", "08"),
        "prefijo_csv": "caracteristicas_ravdess8",
        "carpeta_modelos": "models_ravdess8",
        "carpeta_salida": "output_base",
    },
    "RAVDESS_4": {
        "fuente": "RAVDESS",
        "codigos": ("01", "03", "04", "05"),
        "prefijo_csv": "caracteristicas_ravdess",
        "carpeta_modelos": "models",
        "carpeta_salida": "output_base_ravdess4",
    },
    "ESPANOL_8": {
        "fuente": "ACTRICES",
        "codigos": ("01", "02", "03", "04", "05", "06", "07", "08"),
        "prefijo_csv": "caracteristicas_espanol8",
        "carpeta_modelos": "models_espanol8",
        "carpeta_salida": "output_base_espanol8",
    },
    "ESPANOL_4": {
        "fuente": "ACTRICES",
        "codigos": ("01", "03", "04", "05"),
        "prefijo_csv": "caracteristicas_prueba",
        "carpeta_modelos": "models_prueba",
        "carpeta_salida": "output_base_espanol",
    },
}

if EXPERIMENTO not in _EXPERIMENTOS:
    raise ValueError(f"EXPERIMENTO debe ser uno de: {', '.join(_EXPERIMENTOS)}")

_cfg = _EXPERIMENTOS[EXPERIMENTO]

# "RAVDESS" o "ACTRICES" (audios en español)
FUENTE_DATOS = _cfg["fuente"]

# Emociones activas: código -> nombre, y lista ordenada de clases.
EMOCIONES = {codigo: EMOCIONES_8[codigo] for codigo in _cfg["codigos"]}
CLASES = list(EMOCIONES.values())

# Emociones activas del corpus en español: clave del archivo -> (código, nombre).
EMOCIONES_ACTRICES = {
    clave: (codigo, EMOCIONES[codigo])
    for clave, codigo in CLAVES_ESPANOL.items()
    if codigo in EMOCIONES
}

# Vectores de características (relativos a la carpeta del proyecto).
RUTA_CSV_OG = f"{_cfg['prefijo_csv']}.csv"
RUTA_CSV_MFCC = f"{_cfg['prefijo_csv']}_mfcc.csv"
RUTA_CSV_LPC = f"{_cfg['prefijo_csv']}_lpc.csv"

# models/ queda reservada para la interfaz web (RAVDESS, 4 emociones).
CARPETA_MODELOS = Path(_cfg["carpeta_modelos"])
CARPETA_SALIDA_BASE = Path(_cfg["carpeta_salida"])
