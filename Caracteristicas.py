
import librosa
import numpy as np
import parselmouth
import soundfile as sf
import pandas as pd

from pathlib import Path
from parselmouth.praat import call


# ============================================================
# 1. CONFIGURACIÓN GENERAL
# ============================================================

# Selecciona "ACTRICES" para los audios anonimizados o "RAVDESS" para
# recuperar la fuente original. Las características extraídas son las mismas.
FUENTE_DATOS = "ACTRICES"

RUTA_RAVDESS = Path("RAVDESS/Audio_Speech_Actors_01-24")
RUTA_PRUEBA = Path("audios_wav_16k_mono")

RUTA_CSV = "caracteristicas_ravdess.csv"
RUTA_CSV_PRUEBA = "caracteristicas_prueba.csv"

if FUENTE_DATOS == "ACTRICES":
    RUTA_AUDIOS_ACTIVA = RUTA_PRUEBA
    RUTA_CSV_ACTIVA = RUTA_CSV_PRUEBA
elif FUENTE_DATOS == "RAVDESS":
    RUTA_AUDIOS_ACTIVA = RUTA_RAVDESS
    RUTA_CSV_ACTIVA = RUTA_CSV
else:
    raise ValueError('FUENTE_DATOS debe ser "ACTRICES" o "RAVDESS".')

EMOCIONES = {
    "01": "Neutral",
    "03": "Felicidad",
    "04": "Tristeza",
    "05": "Enojo"
}

EMOCIONES_ACTRICES = {
    "NEUTRALIDAD": ("01", "Neutral"),
    "FELICIDAD": ("03", "Felicidad"),
    "TRISTEZA": ("04", "Tristeza"),
    "ENOJO": ("05", "Enojo")
}

# Frecuencia de muestreo para las características principales
sr = 16000

# Configuración de ventanas
duracion_ventana = 0.025  # 25 ms
duracion_salto = 0.010    # 10 ms

win_length = int(sr * duracion_ventana)  # 400 muestras
hop_length = int(sr * duracion_salto)    # 160 muestras

# FFT
n_fft = 512

# Parámetros LPC
orden_lpc = 16


# ============================================================
# 2. CARGA DE AUDIO
# ============================================================

def leer_audio(ruta):

    audio, sr_audio = librosa.load(
        ruta,
        sr=sr,
        mono=True
    )

    return audio, sr_audio


# Se utiliza la frecuencia original para Praat
def leer_audio_original(ruta):

    audio_original, sr_original = sf.read(ruta)

    # Convertir a mono si tiene dos canales
    if audio_original.ndim > 1:
        audio_original = np.mean(audio_original, axis=1)

    audio_original = audio_original.astype(np.float64)

    return audio_original, sr_original


# ============================================================
# 3. EXTRACCIÓN DE LPC
# ============================================================

def extraer_lpc(audio):

    longitud_ventana = win_length
    longitud_salto = hop_length

    ventanas = []
    valores_rms = []

    # Segmentar el audio
    for inicio in range(
        0,
        len(audio) - longitud_ventana + 1,
        longitud_salto
    ):

        ventana = audio[inicio:inicio + longitud_ventana]

        rms = np.sqrt(np.mean(ventana ** 2))

        ventanas.append(ventana)
        valores_rms.append(rms)

    valores_rms = np.array(valores_rms)

    if len(valores_rms) == 0:
        return (
            np.full(orden_lpc, np.nan),
            np.full(orden_lpc, np.nan)
        )

    # Seleccionar ventanas con suficiente energía
    umbral_rms = max(
        0.10 * np.max(valores_rms),
        1e-4
    )

    indices_activas = np.where(
        valores_rms >= umbral_rms
    )[0]

    # Ventana de Hamming
    ventana_hamming = np.hamming(longitud_ventana)

    coeficientes_por_ventana = []

    for indice in indices_activas:

        ventana_actual = ventanas[indice].astype(np.float64)

        ventana_ponderada = ventana_actual * ventana_hamming

        try:

            coeficientes = librosa.lpc(
                ventana_ponderada,
                order=orden_lpc
            )

            if np.all(np.isfinite(coeficientes)):

                # Excluir el coeficiente a0
                coeficientes_por_ventana.append(
                    coeficientes[1:]
                )

        except Exception:
            continue

    if len(coeficientes_por_ventana) == 0:
        return (
            np.full(orden_lpc, np.nan),
            np.full(orden_lpc, np.nan)
        )

    matriz_lpc = np.array(coeficientes_por_ventana)

    # Media y desviación estándar
    lpc_promedio = np.mean(matriz_lpc, axis=0)
    lpc_desviacion = np.std(matriz_lpc, axis=0)

    return lpc_promedio, lpc_desviacion


# ============================================================
# 4. EXTRACCIÓN DE MFCC
# ============================================================

def extraer_mfcc(audio):

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=16,
        n_fft=n_fft,
        win_length=win_length,
        hop_length=hop_length,
        n_mels=128
    )

    mfcc_promedio = np.mean(mfcc, axis=1)
    mfcc_desviacion = np.std(mfcc, axis=1)

    return mfcc_promedio, mfcc_desviacion


# ============================================================
# 5. EXTRACCIÓN DE F0
# ============================================================

def extraer_f0(audio, audio_original, sr_original):

    f0, voiced_flag, voiced_probs = librosa.pyin(
        audio,
        fmin=60,
        fmax=500,
        sr=sr,
        frame_length=2048,
        hop_length=hop_length
    )

    # Conservar únicamente valores válidos
    f0_validas = f0[np.isfinite(f0)]

    # Usar Praat solo si pYIN no encontró ninguna trama periódica.
    if f0_validas.size == 0:
        # Si pYIN no encontró ninguna frecuencia fundamental válida, usar Praat para estimarla.
        # Praat funciona de la siguiente manera:
        # 1. Crear un objeto Sound a partir del audio original.
        # 2. Llamar a la función "To Pitch" de Praat para estimar la frecuencia fundamental.
        # 3. Extraer los valores de frecuencia y filtrar los no finitos y los menores o iguales a 0.
        sonido = parselmouth.Sound(audio_original, sampling_frequency=sr_original)
        pitch = call(sonido, "To Pitch", 0.0, 60, 500)
        f0_praat = np.asarray(pitch.selected_array["frequency"], dtype=float)
        f0_validas = f0_praat[np.isfinite(f0_praat) & (f0_praat > 0)]

    if f0_validas.size == 0:
        return np.nan, np.nan

    f0_promedio = np.mean(f0_validas)
    f0_desviacion = np.std(f0_validas)

    return f0_promedio, f0_desviacion


# ============================================================
# 6. EXTRACCIÓN DE RMS
# ============================================================

def extraer_rms(audio):

    rms = librosa.feature.rms(
        y=audio,
        frame_length=win_length,
        hop_length=hop_length
    )

    rms_promedio = np.mean(rms)
    rms_desviacion = np.std(rms)

    return rms_promedio, rms_desviacion


# ============================================================
# 7. EXTRACCIÓN DE ZCR
# ============================================================

def extraer_zcr(audio):

    zcr = librosa.feature.zero_crossing_rate(
        y=audio,
        frame_length=win_length,
        hop_length=hop_length
    )

    zcr_promedio = np.mean(zcr)

    return zcr_promedio


# ============================================================
# 8. EXTRACCIÓN DE CENTROIDE ESPECTRAL
# ============================================================

def extraer_centroide(audio):

    centroide = librosa.feature.spectral_centroid(
        y=audio,
        sr=sr,
        n_fft=n_fft,
        win_length=win_length,
        hop_length=hop_length
    )

    centroide_promedio = np.mean(centroide)
    centroide_desviacion = np.std(centroide)

    return centroide_promedio, centroide_desviacion


# ============================================================
# 9. EXTRACCIÓN DE JITTER, SHIMMER Y HNR
# ============================================================

def extraer_jitter_shimmer_HNR(audio, sr_original):

    sound = parselmouth.Sound(
        audio,
        sampling_frequency=sr_original
    )

    point_process = call(
        sound,
        "To PointProcess (periodic, cc)",
        60, 400
    )

    jitter_local = call(
        point_process,
        "Get jitter (local)",
        0, 0, 0.0001, 0.02, 1.3
    )

    shimmer_local = call(
        [sound, point_process],
        "Get shimmer (local)",
        0, 0, 0.0001, 0.02, 1.3, 1.6
    )

    harmonicity = call(
        sound,
        "To Harmonicity (cc)",
        0.01, 60, 0.1, 1.0
    )

    hnr = call(
        harmonicity,
        "Get mean",
        0, 0
    )

    return jitter_local, shimmer_local, hnr


# ============================================================
# 10. AGREGAR VECTORES AL DICCIONARIO
# ============================================================

def agregar_vector(fila, nombre, valores):

    valores = np.asarray(valores).flatten()

    for i, valor in enumerate(valores, start=1):

        fila[f"{nombre}_{i}"] = float(valor)


# ============================================================
# 11. EXTRAER TODAS LAS CARACTERÍSTICAS DE UN AUDIO
# ============================================================

def extraer_caracteristicas_audio(ruta_audio):

    fila = {}

    # Cargar audio a 16 kHz
    audio_16000, sr_audio = leer_audio(ruta_audio)

    # Cargar audio a frecuencia original
    audio_original, sr_original = leer_audio_original(ruta_audio)


    # ---------------- MFCC ----------------

    mfcc_promedio, mfcc_desviacion = extraer_mfcc(audio_16000)

    agregar_vector(fila, "mfcc_media", mfcc_promedio)
    agregar_vector(fila, "mfcc_std", mfcc_desviacion)


    # ---------------- LPC ----------------

    lpc_promedio, lpc_desviacion = extraer_lpc(audio_16000)

    agregar_vector(fila, "lpc_media", lpc_promedio)
    agregar_vector(fila, "lpc_std", lpc_desviacion)


    # ---------------- F0 ----------------

    f0_promedio, f0_desviacion = extraer_f0(
        audio_16000,
        audio_original,
        sr_original
    )

    fila["f0_promedio"] = f0_promedio
    fila["f0_desviacion"] = f0_desviacion


    # ---------------- RMS ----------------

    rms_promedio, rms_desviacion = extraer_rms(audio_16000)

    fila["rms_promedio"] = rms_promedio
    fila["rms_desviacion"] = rms_desviacion


    # ---------------- ZCR ----------------

    fila["zcr"] = extraer_zcr(audio_16000)


    # ---------------- CENTROIDE ----------------

    centroide_promedio, centroide_desviacion = extraer_centroide(
        audio_16000
    )

    fila["centroide_promedio"] = centroide_promedio
    fila["centroide_desviacion"] = centroide_desviacion


    # ---------------- JITTER, SHIMMER Y HNR ----------------

    jitter, shimmer, hnr = extraer_jitter_shimmer_HNR(
        audio_original,
        sr_original
    )

    fila["jitter"] = jitter
    fila["shimmer"] = shimmer
    fila["hnr"] = hnr

    return fila


# ============================================================
# 12. GENERAR CSV DE CARACTERÍSTICAS
# ============================================================

def obtener_identificadores_audio(ruta):
    """Devuelve actor, código y emoción según la fuente configurada."""
    nombre = ruta.stem

    if FUENTE_DATOS == "RAVDESS":
        partes = nombre.split("-")

        if len(partes) != 7:
            return None

        emocion_codigo = partes[2]
        actor_codigo = partes[6]

        if emocion_codigo not in EMOCIONES or int(actor_codigo) % 2 != 0:
            return None

        return actor_codigo, emocion_codigo, EMOCIONES[emocion_codigo]

    partes = nombre.split("_")

    if len(partes) != 3:
        return None

    actriz_codigo, emocion_nombre, frase_codigo = partes

    if (
        not actriz_codigo.startswith("ACTRIZ")
        or not actriz_codigo[6:].isdigit()
        or emocion_nombre not in EMOCIONES_ACTRICES
        or not frase_codigo.isdigit()
    ):
        return None

    actor_codigo = actriz_codigo.replace("ACTRIZ", "")
    emocion_codigo, emocion = EMOCIONES_ACTRICES[emocion_nombre]

    return actor_codigo, emocion_codigo, emocion


def generar_csv_ravdess():

    registros = []
    errores = []

    # Buscar todos los archivos WAV de la fuente activa
    archivos = list(RUTA_AUDIOS_ACTIVA.rglob("*.wav"))

    print(f"Audios encontrados: {len(archivos)}")

    for i, ruta in enumerate(archivos, start=1):

        try:

            identificadores = obtener_identificadores_audio(ruta)

            if identificadores is None:
                continue

            actor_codigo, emocion_codigo, emocion = identificadores

            # Extraer características
            caracteristicas = extraer_caracteristicas_audio(str(ruta))

            # Agregar información de identificación
            caracteristicas["archivo"] = ruta.name
            caracteristicas["actor"] = actor_codigo
            caracteristicas["emocion_codigo"] = emocion_codigo
            caracteristicas["emocion"] = emocion

            registros.append(caracteristicas)

            print(
                f"[{i}/{len(archivos)}] Procesado: {ruta.name}"
            )

        except Exception as e:

            errores.append({
                "archivo": ruta.name,
                "error": str(e)
            })

            print(f"Error en {ruta.name}: {e}")


    # ========================================================
    # 13. CREAR Y GUARDAR DATAFRAME
    # ========================================================

    df = pd.DataFrame(registros)

    if df.empty:
        print("No se procesaron audios. Revisa la ruta y los filtros.")
        return df

    # Ordenar columnas de identificación al principio
    columnas_id = [
        "archivo",
        "actor",
        "emocion_codigo",
        "emocion"
    ]

    otras_columnas = [
        columna for columna in df.columns
        if columna not in columnas_id
    ]

    df = df[columnas_id + otras_columnas]

    # Guardar CSV
    df.to_csv(
        RUTA_CSV_ACTIVA,
        index=False,
        encoding="utf-8-sig"
    )


    # ========================================================
    # 14. INFORMACIÓN DEL PROCESAMIENTO
    # ========================================================

    print("\n===== PROCESAMIENTO FINALIZADO =====")

    print(f"Audios encontrados: {len(archivos)}")
    print(f"Audios procesados: {len(df)}")
    print(f"Audios con errores: {len(errores)}")

    print(f"Total de características: {len(otras_columnas)}")

    print(f"CSV generado: {RUTA_CSV_ACTIVA}")

    # Distribución de emociones
    print("\nDistribución de emociones:")

    print(df["emocion"].value_counts())

    # Guardar registro de errores si existen
    if errores:

        pd.DataFrame(errores).to_csv(
            "errores_procesamiento.csv",
            index=False,
            encoding="utf-8-sig"
        )

        print("\nSe generó errores_procesamiento.csv")


    return df


# ============================================================
# 15. EJECUTAR PROCESAMIENTO
# ============================================================

df_ravdess = generar_csv_ravdess()
