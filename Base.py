import json
import shutil
import sys
import traceback
import urllib.request
import zipfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ============================================================
# CONFIGURACIÓN DEL EXPERIMENTO ACTIVO (ver config.py)
# ============================================================

from config import (
    CARPETA_MODELOS,
    CARPETA_SALIDA_BASE,
    CLASES,
    EMOCIONES,
    EMOCIONES_ACTRICES,
    FUENTE_DATOS,
)

BASE_DIR = Path(__file__).resolve().parent
RUTA_RAVDESS = BASE_DIR / "RAVDESS" / "Audio_Speech_Actors_01-24"
RUTA_ESPANOL = BASE_DIR / "audio_espanol"
RUTA_MODELOS = BASE_DIR / CARPETA_MODELOS
CARPETA_SALIDA = BASE_DIR / CARPETA_SALIDA_BASE

# Emociones de RAVDESS que se conservan (las demás se borran al filtrar).
EMOCIONES_RAVDESS = EMOCIONES

# Orden y colores de las emociones en gráficas.
ORDEN_EMOCIONES = CLASES
COLORES_EMOCIONES = {
    "Neutral": "#22d3ee",
    "Calma": "#a78bfa",
    "Felicidad": "#34d399",
    "Tristeza": "#3b82f6",
    "Enojo": "#ef4444",
    "Miedo": "#f59e0b",
    "Asco": "#84cc16",
    "Sorpresa": "#ec4899",
}

# Emociones seleccionadas del corpus en español: clave del archivo -> (código, nombre).
EMOCIONES_ESPANOL_ACTIVAS = EMOCIONES_ACTRICES

EMOCIONES_ESPANOL_TODAS = {
    "NEUTRALIDAD": "Neutral",
    "CALMA": "Calma",
    "FELICIDAD": "Felicidad",
    "TRISTEZA": "Tristeza",
    "ENOJO": "Enojo",
    "MIEDO": "Miedo",
    "SORPRESA": "Sorpresa",
    "ASCO": "Asco",
}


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


def guardar_figura(nombre):
    ruta = CARPETA_SALIDA / nombre
    plt.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Figura guardada: {ruta.name}")


# ============================================================
# FLUJO RAVDESS ORIGINAL
# ============================================================

def descargar_ravdess():
    if RUTA_RAVDESS.exists() and any(RUTA_RAVDESS.glob("Actor_*")):
        print("El corpus RAVDESS ya está en el proyecto; se omite la descarga.")
        return

    url = "https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip?download=1"
    archivo_zip = BASE_DIR / "Audio_Speech_Actors_01-24.zip"

    if not archivo_zip.exists():
        print("Descargando RAVDESS...")
        urllib.request.urlretrieve(url, archivo_zip)
        print("Descarga finalizada.")
    else:
        print("El archivo ZIP ya existe.")

    if not archivo_zip.exists():
        print("No se encontró el archivo ZIP.")
        return

    tamano_mb = archivo_zip.stat().st_size / (1024 ** 2)
    print(f"Archivo: {archivo_zip} ({tamano_mb:.2f} MB)")

    try:
        with zipfile.ZipFile(archivo_zip, "r") as zip_ref:
            archivo_danado = zip_ref.testzip()
            if archivo_danado is not None:
                print("Archivo dañado:", archivo_danado)
                return
            zip_ref.extractall(BASE_DIR / "RAVDESS")
            print("Corpus RAVDESS descomprimido correctamente.")
    except zipfile.BadZipFile:
        print("El archivo descargado no es un ZIP válido.")


def filtrar_audios_femeninos():
    if not RUTA_RAVDESS.exists():
        print("No se encontró el directorio de actores RAVDESS.")
        return

    # Solo lectura: los actores masculinos se omiten del análisis, no se borran.
    conservados, omitidos, total_audios = 0, 0, 0
    for carpeta in sorted(RUTA_RAVDESS.iterdir()):
        if carpeta.is_dir() and carpeta.name.startswith("Actor_"):
            actor = int(carpeta.name.split("_")[1])
            if actor % 2 == 0:
                audios = list(carpeta.glob("*.wav"))
                conservados += 1
                total_audios += len(audios)
                print(f"Actriz {carpeta.name}: {len(audios)} audios")
            else:
                omitidos += 1
                print(f"Omitiendo {carpeta.name} (actor masculino)")

    print("\nFILTRADO FINALIZADO")
    print("-" * 45)
    print(f"Actrices incluidas: {conservados}")
    print(f"Actores masculinos omitidos: {omitidos}")
    print(f"Total de audios femeninos: {total_audios}")


def filtrar_emociones_ravdess():
    # Solo lectura: las emociones fuera del experimento activo se omiten, no se borran,
    # para poder alternar entre RAVDESS_4 y RAVDESS_8 sin perder audios.
    conservados, eliminados = 0, 0
    registros = []

    for carpeta in sorted(RUTA_RAVDESS.iterdir()):
        if carpeta.is_dir() and carpeta.name.startswith("Actor_"):
            actor = int(carpeta.name.split("_")[1])
            if actor % 2 != 0:
                continue
            for archivo in sorted(carpeta.glob("*.wav")):
                identificadores = archivo.stem.split("-")
                codigo_emocion = identificadores[2]
                if codigo_emocion in EMOCIONES_RAVDESS:
                    registros.append({
                        "Archivo": archivo.name,
                        "Ruta": str(archivo),
                        "Actor": actor,
                        "Codigo_Emocion": codigo_emocion,
                        "Emocion": EMOCIONES_RAVDESS[codigo_emocion],
                    })
                    conservados += 1
                else:
                    eliminados += 1

    df = pd.DataFrame(registros)
    print("\nFILTRADO DE EMOCIONES FINALIZADO")
    print("-" * 45)
    print(f"Audios incluidos ({len(EMOCIONES_RAVDESS)} emociones): {conservados}")
    print(f"Audios omitidos (otras emociones): {eliminados}")
    return df


# ============================================================
# FLUJO ESPAÑOL (audio_espanol, MODO LECTURA SIN BORRAR ARCHIVOS)
# ============================================================

def analizar_corpus_espanol():
    if not RUTA_ESPANOL.exists():
        raise FileNotFoundError(f"No se encontró el directorio: {RUTA_ESPANOL}")

    registros_totales = []
    registros_4emo = []

    print("ANÁLISIS DEL CORPUS EN ESPAÑOL (audio_espanol)")
    print("=" * 55)

    carpetas_actrices = sorted(
        [c for c in RUTA_ESPANOL.iterdir() if c.is_dir() and c.name.startswith("ACTRIZ")]
    )

    for carpeta in carpetas_actrices:
        actor_num = int(carpeta.name.replace("ACTRIZ", ""))
        wavs = sorted(carpeta.glob("*.wav"))
        validos_4 = 0
        for archivo in wavs:
            partes = archivo.stem.split("_")
            if len(partes) != 3:
                continue
            _, emo_clave, frase_str = partes
            emo_legible = EMOCIONES_ESPANOL_TODAS.get(emo_clave, emo_clave)
            registros_totales.append({
                "Archivo": archivo.name,
                "Ruta": str(archivo),
                "Actor": actor_num,
                "Actriz": carpeta.name,
                "Emocion_Original": emo_legible,
                "Frase": int(frase_str) if frase_str.isdigit() else 0,
            })
            if emo_clave in EMOCIONES_ESPANOL_ACTIVAS:
                cod_emo, emo_4 = EMOCIONES_ESPANOL_ACTIVAS[emo_clave]
                registros_4emo.append({
                    "Archivo": archivo.name,
                    "Ruta": str(archivo),
                    "Actor": actor_num,
                    "Actriz": carpeta.name,
                    "Codigo_Emocion": cod_emo,
                    "Emocion": emo_4,
                    "Frase": int(frase_str) if frase_str.isdigit() else 0,
                })
                validos_4 += 1

        print(
            f"Actriz {carpeta.name}: {len(wavs)} audios totales | "
            f"{validos_4} seleccionados ({len(EMOCIONES_ESPANOL_ACTIVAS)} emociones)"
        )

    df_total = pd.DataFrame(registros_totales)
    df_4emo = pd.DataFrame(registros_4emo)

    print("\nRESUMEN DEL CORPUS EN ESPAÑOL (SIN MODIFICAR ARCHIVOS)")
    print("-" * 55)
    print(f"Actrices totales: {len(carpetas_actrices)}")
    print(f"Grabaciones WAV totales (8 emociones): {len(df_total)}")
    print(f"Grabaciones seleccionadas ({len(EMOCIONES_ESPANOL_ACTIVAS)} emociones objetivo): {len(df_4emo)}")
    print(f"Grabaciones omitidas (otras emociones): {len(df_total) - len(df_4emo)}")

    print("\nCONTEO EN LAS 8 EMOCIONES GRABADAS:")
    print(df_total["Emocion_Original"].value_counts().to_string())

    return df_total, df_4emo


# ============================================================
# VISUALIZACIÓN DE DATOS ACÚSTICOS Y DURACIÓN
# ============================================================

def visualizar_distribucion_emociones(df, titulo_corpus):
    orden_emociones = ORDEN_EMOCIONES
    conteo = df["Emocion"].value_counts().reindex(orden_emociones).fillna(0).astype(int)
    porcentajes = (conteo / len(df)) * 100

    print(f"\nDISTRIBUCIÓN DE LAS {len(orden_emociones)} EMOCIONES OBJETIVO")
    print("-" * 55)
    for emocion in orden_emociones:
        print(f"{emocion:10s}: {conteo[emocion]:4d} ({porcentajes[emocion]:6.2f}%)")

    colores = [COLORES_EMOCIONES[e] for e in orden_emociones]
    plt.figure(figsize=(max(10, 1.6 * len(orden_emociones)), 5.5))
    barras = plt.bar(
        conteo.index,
        conteo.values,
        color=colores,
        edgecolor="#1e293b",
        linewidth=1.2,
    )
    for barra in barras:
        altura = barra.get_height()
        plt.text(
            barra.get_x() + barra.get_width() / 2,
            altura + max(conteo.values) * 0.02,
            f"{int(altura)} ({altura / len(df) * 100:.1f}%)",
            ha="center",
            fontsize=11 if len(orden_emociones) <= 4 else 9,
            fontweight="bold",
        )

    plt.title(f"Distribución de emociones ({titulo_corpus})", fontsize=14, fontweight="bold")
    plt.xlabel("Emoción", fontsize=12)
    plt.ylabel("Número de grabaciones", fontsize=12)
    plt.ylim(0, max(conteo.values) * 1.18)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    guardar_figura("distribucion_emociones.png")


def duracion_analisis(df, titulo_corpus):
    print("\nESTADÍSTICAS GENERALES DE DURACIÓN (segundos)")
    print("-" * 55)
    print(df["Duracion"].describe().round(3).to_string())

    print("\nDURACIÓN POR EMOCIÓN (segundos)")
    print("-" * 55)
    estadisticas_duracion = df.groupby("Emocion")["Duracion"].agg(
        ["count", "mean", "std", "min", "median", "max"]
    )
    print(estadisticas_duracion.round(3).to_string())

    # 1. Histograma general de duración
    plt.figure(figsize=(10, 5))
    plt.hist(
        df["Duracion"],
        bins=28,
        color="#6366f1",
        edgecolor="black",
        alpha=0.85,
    )
    media_dur = df["Duracion"].mean()
    mediana_dur = df["Duracion"].median()
    plt.axvline(media_dur, color="#dc2626", linestyle="--", linewidth=2, label=f"Media: {media_dur:.2f} s")
    plt.axvline(mediana_dur, color="#059669", linestyle=":", linewidth=2, label=f"Mediana: {mediana_dur:.2f} s")
    plt.title(f"Distribución de duración de grabaciones ({titulo_corpus})", fontsize=13, fontweight="bold")
    plt.xlabel("Duración (segundos)")
    plt.ylabel("Número de grabaciones")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    guardar_figura("histograma_duracion.png")

    # 2. Caja de duración global
    plt.figure(figsize=(9, 4))
    plt.boxplot(
        df["Duracion"],
        orientation="horizontal",
        patch_artist=True,
        boxprops=dict(facecolor="#a855f7", alpha=0.55),
    )
    plt.title(f"Diagrama de caja de duración ({titulo_corpus})", fontsize=13, fontweight="bold")
    plt.xlabel("Duración (segundos)")
    plt.yticks([1], [titulo_corpus])
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    guardar_figura("caja_duracion.png")

    # 3. Caja de duración por emoción
    orden_emociones = ORDEN_EMOCIONES
    colores_caja = [COLORES_EMOCIONES[e] for e in orden_emociones]
    datos_duracion = [df[df["Emocion"] == emo]["Duracion"] for emo in orden_emociones]

    fig, ax = plt.subplots(figsize=(10, 5.5))
    bp = ax.boxplot(datos_duracion, tick_labels=orden_emociones, patch_artist=True)
    for patch, color in zip(bp["boxes"], colores_caja):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    ax.set_title(f"Distribución de duración por emoción ({titulo_corpus})", fontsize=13, fontweight="bold")
    ax.set_xlabel("Emoción")
    ax.set_ylabel("Duración (segundos)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    guardar_figura("caja_duracion_por_emocion.png")


def analizar_duracion_por_actriz_y_particion(df):
    """Muestra estadísticas y gráfica por actriz indicando partición Train / Val / Test."""
    actrices_val = {3, 13, 15}
    actrices_test = {1, 2, 6, 16}

    def obtener_particion(actor):
        if actor in actrices_test:
            return "Prueba"
        if actor in actrices_val:
            return "Validación"
        return "Entrenamiento"

    df = df.copy()
    df["Particion"] = df["Actor"].apply(obtener_particion)

    print("\nDISTRIBUCIÓN POR PARTICIÓN (INDEPENDIENTE POR ACTRIZ, SEMILLA=42)")
    print("-" * 55)
    resumen_part = df.groupby("Particion").agg(
        Audios=("Archivo", "count"),
        Actrices=("Actor", "nunique"),
        Duracion_Media=("Duracion", "mean"),
        Duracion_Std=("Duracion", "std"),
    )
    print(resumen_part.round(3).to_string())

    print("\nDURACIÓN MEDIA POR ACTRIZ")
    print("-" * 55)
    resumen_act = df.groupby(["Actor", "Particion"])["Duracion"].agg(["count", "mean", "std", "min", "max"])
    print(resumen_act.round(3).to_string())

    orden_actores = sorted(df["Actor"].unique())
    etiquetas = [f"A{a:02d}" for a in orden_actores]
    datos_act = [df[df["Actor"] == a]["Duracion"] for a in orden_actores]
    mapa_colores = {"Entrenamiento": "#6366f1", "Validación": "#f59e0b", "Prueba": "#10b981"}
    colores = [mapa_colores[obtener_particion(a)] for a in orden_actores]

    fig, ax = plt.subplots(figsize=(12, 5.5))
    bp = ax.boxplot(datos_act, tick_labels=etiquetas, patch_artist=True)
    for patch, c in zip(bp["boxes"], colores):
        patch.set_facecolor(c)
        patch.set_alpha(0.68)

    from matplotlib.patches import Patch
    leyenda = [
        Patch(facecolor="#6366f1", alpha=0.68, label="Entrenamiento (10 actrices, 320 audios)"),
        Patch(facecolor="#f59e0b", alpha=0.68, label="Validación (3 actrices, 96 audios)"),
        Patch(facecolor="#10b981", alpha=0.68, label="Prueba (4 actrices, 128 audios)"),
    ]
    ax.legend(handles=leyenda, loc="upper right")
    ax.set_title("Duración por actriz y partición experimental (Español)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Actriz")
    ax.set_ylabel("Duración (segundos)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    guardar_figura("duracion_por_actriz_particion.png")


# ============================================================
# DISTRIBUCIÓN DE LOS RESULTADOS DE LOS 12 MODELOS ENTRENADOS
# ============================================================

def analizar_resultados_modelos(carpeta_modelos, titulo_corpus):
    if not carpeta_modelos.exists():
        print(f"\nNo se encontró carpeta de modelos: {carpeta_modelos}")
        return

    import re
    filas = []
    clases = ORDEN_EMOCIONES
    cols_f1 = [f"F1_{c}" for c in clases]

    for sub in sorted(carpeta_modelos.iterdir()):
        if not sub.is_dir():
            continue
        partes = sub.name.split("_")
        if len(partes) < 3:
            continue
        modelo_tipo, vector_tipo = partes[0], partes[1]
        meta_path = sub / f"{sub.name}_metadatos.json"
        salida_path = sub / f"{sub.name}_salida.txt"
        if not meta_path.exists() or not salida_path.exists():
            continue

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        texto = salida_path.read_text(encoding="utf-8", errors="replace")

        m_test = re.search(r"Exactitud en prueba:\s*([0-9.]+)", texto)
        m_val = re.search(r"Exactitud en validación:\s*([0-9.]+)", texto)
        m_tr = re.search(r"Exactitud en entrenamiento:\s*([0-9.]+)", texto)
        m_macro = re.search(r"macro avg\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)", texto)

        test_acc = float(m_test.group(1)) if m_test else meta.get("exactitud_prueba")
        val_acc = float(m_val.group(1)) if m_val else meta.get("exactitud_validacion")
        tr_acc = float(m_tr.group(1)) if m_tr else meta.get("exactitud_entrenamiento")
        macro_f1 = float(m_macro.group(3)) if m_macro else meta.get("macro_f1_prueba")

        rep_idx = texto.find("REPORTE DE CLASIFICACIÓN")
        rep_txt = texto[rep_idx:] if rep_idx != -1 else texto
        f1_clases = {}
        rec_clases = {}
        for cls in clases:
            m_c = re.search(rf"{cls}\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+\d+", rep_txt)
            f1_clases[f"F1_{cls}"] = float(m_c.group(3)) if m_c else np.nan
            rec_clases[f"Rec_{cls}"] = float(m_c.group(2)) if m_c else np.nan

        filas.append({
            "ID": sub.name,
            "Modelo": modelo_tipo,
            "Vector": vector_tipo,
            "Etiqueta": f"{modelo_tipo}_{vector_tipo}",
            "Train_Acc": tr_acc,
            "Val_Acc": val_acc,
            "Test_Acc": test_acc,
            "Macro_F1": macro_f1,
            **f1_clases,
            **rec_clases,
        })

    if not filas:
        print("\nNo se encontraron resultados de modelos para graficar.")
        return

    df_res = pd.DataFrame(filas).sort_values("Test_Acc", ascending=False).reset_index(drop=True)

    print(f"\nDISTRIBUCIÓN DE RESULTADOS DE LOS {len(df_res)} MODELOS ({titulo_corpus})")
    print("=" * 85)
    cols_mostrar = [
        "Etiqueta", "Train_Acc", "Val_Acc", "Test_Acc", "Macro_F1", *cols_f1,
    ]
    print(df_res[cols_mostrar].round(4).to_string(index=False))

    print(f"\nESTADÍSTICAS DESCRIPTIVAS DE LOS {len(df_res)} MODELOS EN PRUEBA")
    print("-" * 55)
    print(
        df_res[["Train_Acc", "Val_Acc", "Test_Acc", "Macro_F1", *cols_f1]]
        .describe()
        .loc[["mean", "std", "min", "50%", "max"]]
        .round(4)
        .to_string()
    )

    print("\nPROMEDIO POR FAMILIA DE CLASIFICADOR")
    print("-" * 55)
    print(df_res.groupby("Modelo")[["Train_Acc", "Val_Acc", "Test_Acc", "Macro_F1"]].mean().round(4).to_string())

    print("\nPROMEDIO POR VECTOR ACÚSTICO")
    print("-" * 55)
    print(df_res.groupby("Vector")[["Train_Acc", "Val_Acc", "Test_Acc", "Macro_F1"]].mean().round(4).to_string())

    # Figura 1: Comparativa de Exactitud (Train, Val, Test) y Macro-F1 en los 12 modelos
    x = np.arange(len(df_res))
    ancho = 0.25
    fig, ax = plt.subplots(figsize=(13, 6))
    if df_res["Val_Acc"].notna().all():
        ax.bar(x - ancho, df_res["Val_Acc"] * 100, width=ancho, label="Exactitud Validación", color="#f59e0b", alpha=0.85)
        ax.bar(x, df_res["Test_Acc"] * 100, width=ancho, label="Exactitud Prueba", color="#8b5cf6", edgecolor="black")
        ax.bar(x + ancho, df_res["Macro_F1"] * 100, width=ancho, label="Macro-F1 Prueba", color="#10b981", alpha=0.9)
    else:
        ax.bar(x - ancho / 2, df_res["Test_Acc"] * 100, width=ancho, label="Exactitud Prueba", color="#8b5cf6", edgecolor="black")
        ax.bar(x + ancho / 2, df_res["Macro_F1"] * 100, width=ancho, label="Macro-F1 Prueba", color="#10b981", alpha=0.9)

    azar = 100 / len(clases)
    ax.axhline(azar, color="#ef4444", linestyle="--", linewidth=1.3, label=f"Azar uniforme ({azar:.1f}%)")
    for idx_b, val_t in enumerate(df_res["Test_Acc"] * 100):
        ax.text(idx_b, val_t + 0.9, f"{val_t:.1f}%", ha="center", fontsize=8.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(df_res["Etiqueta"], rotation=30, ha="right")
    ax.set_ylabel("Porcentaje (%)")
    ax.set_ylim(0, max(62, float(df_res["Test_Acc"].max() * 100) + 10))
    ax.set_title(f"Comparativa de desempeño en los {len(df_res)} modelos ({titulo_corpus})", fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    guardar_figura("distribucion_resultados_modelos.png")

    # Figura 2: Mapa de calor de F1-score por emoción en los 12 modelos
    matriz_f1 = df_res[cols_f1].to_numpy() * 100
    fig, ax = plt.subplots(figsize=(max(9.5, 1.5 * len(clases) + 3), 6.5))
    im = ax.imshow(matriz_f1, cmap="viridis", aspect="auto", vmin=0, vmax=100)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("F1-score en prueba (%)")

    ax.set_xticks(np.arange(len(clases)))
    ax.set_xticklabels(clases, fontsize=11 if len(clases) <= 4 else 9.5, fontweight="bold")
    ax.set_yticks(np.arange(len(df_res)))
    ax.set_yticklabels(df_res["Etiqueta"], fontsize=10)

    for i in range(matriz_f1.shape[0]):
        for j in range(matriz_f1.shape[1]):
            val = matriz_f1[i, j]
            if np.isfinite(val):
                color_txt = "white" if val < 55 else "black"
                ax.text(j, i, f"{val:.1f}%", ha="center", va="center", color=color_txt, fontsize=9, fontweight="bold")

    ax.set_title(f"Distribución de F1-score por emoción en prueba ({titulo_corpus})", fontsize=13, fontweight="bold")
    fig.tight_layout()
    guardar_figura("distribucion_f1_por_emocion.png")


def main():
    if FUENTE_DATOS == "ACTRICES":
        titulo = "Español - audio_espanol"
        _, df_datos = analizar_corpus_espanol()
        df_datos["Duracion"] = df_datos["Ruta"].apply(lambda r: librosa.get_duration(path=r))
        visualizar_distribucion_emociones(df_datos, titulo)
        duracion_analisis(df_datos, titulo)
        analizar_duracion_por_actriz_y_particion(df_datos)
        analizar_resultados_modelos(RUTA_MODELOS, titulo)
    elif FUENTE_DATOS == "RAVDESS":
        titulo = "RAVDESS"
        descargar_ravdess()
        filtrar_audios_femeninos()
        df_datos = filtrar_emociones_ravdess()
        df_datos["Duracion"] = df_datos["Ruta"].apply(lambda r: librosa.get_duration(path=r))
        visualizar_distribucion_emociones(df_datos, titulo)
        duracion_analisis(df_datos, titulo)
        analizar_resultados_modelos(RUTA_MODELOS, titulo)
    else:
        raise ValueError('FUENTE_DATOS debe ser "ACTRICES" o "RAVDESS".')


if __name__ == "__main__":
    CARPETA_SALIDA.mkdir(parents=True, exist_ok=True)
    with (CARPETA_SALIDA / "salida.txt").open("w", encoding="utf-8") as archivo:
        with redirect_stdout(SalidaDuplicada(sys.stdout, archivo)), redirect_stderr(
            SalidaDuplicada(sys.stderr, archivo)
        ):
            try:
                main()
                print(f"\nResultados y figuras guardados en: {CARPETA_SALIDA}")
            except Exception:
                traceback.print_exc(file=archivo)
                raise
