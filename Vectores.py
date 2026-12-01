# En este script tomamos el archivo CSV completo ("caracteristicas_prueba.csv" o
# "caracteristicas_ravdess.csv") y generamos los dos subconjuntos especializados:
# 1. MFCC + características prosódicas/espectrales compartidas (excluye LPC/LPCC)
# 2. LPC/LPCC + características prosódicas/espectrales compartidas (excluye MFCC)

import pandas as pd

from config import RUTA_CSV_LPC, RUTA_CSV_MFCC, RUTA_CSV_OG

# Rutas del experimento activo (ver config.py).
RUTA_ENTRADA = RUTA_CSV_OG
RUTA_SALIDA_MFCC = RUTA_CSV_MFCC
RUTA_SALIDA_LPC = RUTA_CSV_LPC


def generar_vectores(
    ruta_entrada=RUTA_ENTRADA,
    ruta_mfcc=RUTA_SALIDA_MFCC,
    ruta_lpc=RUTA_SALIDA_LPC,
):
    df = pd.read_csv(ruta_entrada)
    first_columns = ["archivo", "actor", "emocion_codigo", "emocion"]

    mfcc_columns = [col for col in df.columns if "mfcc" in col]
    lpc_columns = [col for col in df.columns if "lpc" in col]
    shared_columns = [
        col
        for col in df.columns
        if col not in mfcc_columns
        and col not in lpc_columns
        and col not in first_columns
    ]

    df_mfcc = df[first_columns + mfcc_columns + shared_columns]
    df_lpc = df[first_columns + lpc_columns + shared_columns]

    df_mfcc.to_csv(ruta_mfcc, index=False, encoding="utf-8-sig")
    df_lpc.to_csv(ruta_lpc, index=False, encoding="utf-8-sig")

    print(
        f"Vectores generados desde {ruta_entrada}:\n"
        f"  ALL : {len(mfcc_columns) + len(lpc_columns) + len(shared_columns)} características\n"
        f"  MFCC: {len(mfcc_columns) + len(shared_columns)} características -> {ruta_mfcc}\n"
        f"  LPC : {len(lpc_columns) + len(shared_columns)} características -> {ruta_lpc}"
    )


if __name__ == "__main__":
    generar_vectores()
