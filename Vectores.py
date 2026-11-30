# En este script tomaremos el archivo "caracteristicas_ravdess.csv" y
# generaremos 2 csv más, que representarán:
# 1. Un csv con MFCC (coeficientes cepstrales en las frecuencias de Mel) y los otros valores
# 2. Un csv con LPC (coeficientes lineales predictivos) y los otros valores
# 3. Un csv con todas las características (MFCC y LPC) y los otros valores. <--- ORIGINAL

import pandas as pd

# Cargar el archivo CSV original
# AQUI SE DEBE CARGAR EL CSV DE RAVDESS O DE LAS PRUEBAS CON ACTRICES
#df = pd.read_csv("caracteristicas_ravdess.csv") # nuestro archivo CSV original (3)
df = pd.read_csv("caracteristicas_prueba.csv")

# Separar las columnas de MFCC y LPC
mfcc_columns = [col for col in df.columns if "mfcc" in col]
lpc_columns = [col for col in df.columns if "lpc" in col]

# Crear los DataFrames correspondientes
# Manteniendo las primeras columnas:
# archivo, actor, emocion_codigo, emocion
first_columns = ["archivo", "actor", "emocion_codigo", "emocion"]
df_mfcc = df[mfcc_columns + [col for col in df.columns if col not in mfcc_columns and col not in lpc_columns and col not in first_columns]]
df_lpc = df[lpc_columns + [col for col in df.columns if col not in mfcc_columns and col not in lpc_columns and col not in first_columns]]
df_mfcc = df[first_columns + df_mfcc.columns.tolist()]
df_lpc = df[first_columns + df_lpc.columns.tolist()]

# Guardar los nuevos CSV
#df_mfcc.to_csv("caracteristicas_ravdess_mfcc.csv", index=False)
#df_lpc.to_csv("caracteristicas_ravdess_lpc.csv", index=False)
df_mfcc.to_csv("caracteristicas_prueba_mfcc.csv", index=False)
df_lpc.to_csv("caracteristicas_prueba_lpc.csv", index=False)
