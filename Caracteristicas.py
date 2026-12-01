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

# Selecciona "ACTRICES" para los audios en español (audio_espanol)
# o "RAVDESS" para recuperar la fuente original en inglés.
FUENTE_DATOS = "ACTRICES"

RUTA_RAVDESS = Path("RAVDESS/Audio_Speech_Actors_01-24")
RUTA_PRUEBA = Path("audio_espanol")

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
    "05": "Enojo",
}

EMOCIONES_ACTRICES = {
    "NEUTRALIDAD": ("01", "Neutral"),
    "FELICIDAD": ("03", "Felicidad"),
    "TRISTEZA": ("04", "Tristeza"),
    "ENOJO": ("05", "Enojo"),
}

# Frecuencia de muestreo para las características principales
sr = 16000

# Configuración de ventanas (25 ms ventana, 10 ms salto)
duracion_ventana = 0.025
duracion_salto = 0.010

win_length = int(sr * duracion_ventana)  # 400 muestras
hop_length = int(sr * duracion_salto)    # 160 muestras

# FFT y órdenes cepstrales/predictivos
n_fft = 512
n_mfcc_espanol = 20
orden_lpc = 18
n_lpcc = 18


# ============================================================
# 2. CARGA Y PREPROCESAMIENTO DE AUDIO POR ENUNCIADO
# ============================================================

def leer_audio(ruta):
    audio, sr_audio = librosa.load(ruta, sr=sr, mono=True)
    return audio, sr_audio


def leer_audio_original(ruta):
    audio_original, sr_original = sf.read(ruta)
    if audio_original.ndim > 1:
        audio_original = np.mean(audio_original, axis=1)
    audio_original = audio_original.astype(np.float64)
    return audio_original, sr_original


def preprocesar_enunciado(audio):
    """Recorta silencios extremos, segmenta tramas activas y normaliza ganancia RMS."""
    audio_recortado, _ = librosa.effects.trim(
        audio, top_db=25, frame_length=win_length, hop_length=hop_length
    )
    if len(audio_recortado) < win_length * 4:
        audio_recortado = audio

    intervalos = librosa.effects.split(
        audio_recortado, top_db=22, frame_length=win_length, hop_length=hop_length
    )
    if len(intervalos) > 0:
        audio_activo = np.concatenate([audio_recortado[i:f] for i, f in intervalos])
        proporcion_activa = len(audio_activo) / max(len(audio_recortado), 1)
        tasa_pausas = max(len(intervalos) - 1, 0) / max(len(audio_recortado) / sr, 0.2)
    else:
        audio_activo = audio_recortado
        proporcion_activa = 1.0
        tasa_pausas = 0.0

    if len(audio_activo) < win_length * 4:
        audio_activo = audio_recortado

    rms_activo = float(np.sqrt(np.mean(audio_activo ** 2)) + 1e-8)
    audio_recortado_norm = (audio_recortado / rms_activo) * 0.05
    audio_activo_norm = (audio_activo / rms_activo) * 0.05
    audio_preenfasis = librosa.effects.preemphasis(audio_activo_norm, coef=0.97)

    return (
        audio_recortado_norm,
        audio_activo_norm,
        audio_preenfasis,
        proporcion_activa,
        tasa_pausas,
        len(audio_activo) / sr,
    )


def _log1p_pos(valor):
    return float(np.log1p(max(float(valor), 0.0)))


def _ancho_delta_seguro(n_tramas):
    if n_tramas < 3:
        return 3
    ancho = min(9, n_tramas)
    return ancho if ancho % 2 == 1 else max(3, ancho - 1)


def lpc_a_lpcc(coeficientes_a, num_cep=n_lpcc):
    """Convierte coeficientes LPC a[1..p] en coeficientes cepstrales LPCC ortogonales."""
    p = len(coeficientes_a)
    cep = np.zeros(num_cep, dtype=np.float64)
    for n in range(1, num_cep + 1):
        acumulado = -coeficientes_a[n - 1] if n <= p else 0.0
        for k in range(1, min(n, p + 1)):
            indice_a = n - k
            if 1 <= indice_a <= p:
                acumulado -= (k / n) * cep[k - 1] * coeficientes_a[indice_a - 1]
        cep[n - 1] = acumulado
    return cep


# ============================================================
# 3. EXTRACCIÓN ROBUSTA DE CARACTERÍSTICAS ACÚSTICAS
# ============================================================

def extraer_caracteristicas_audio(ruta_audio):
    """Extrae características invariantes a ganancia/canal y estabilizadas en varianza."""
    fila = {}

    audio_16k, _ = leer_audio(ruta_audio)
    audio_original, sr_original = leer_audio_original(ruta_audio)

    (
        y_norm,
        y_act_norm,
        y_pre,
        proporcion_activa,
        tasa_pausas,
        duracion_activa,
    ) = preprocesar_enunciado(audio_16k)

    # ---------------- 1. MFCC (forma cepstral L2 + dispersión + velocidad) ----------------
    mfcc = librosa.feature.mfcc(
        y=y_pre,
        sr=sr,
        n_mfcc=n_mfcc_espanol,
        n_fft=n_fft,
        win_length=win_length,
        hop_length=hop_length,
        n_mels=64,
    )
    ancho_m = _ancho_delta_seguro(mfcc.shape[1])
    d1_mfcc = (
        librosa.feature.delta(mfcc, order=1, width=ancho_m)
        if mfcc.shape[1] >= 3
        else np.zeros_like(mfcc)
    )
    mfcc_media = np.mean(mfcc, axis=1)
    mfcc_forma_norm = np.zeros_like(mfcc_media)
    mfcc_forma_norm[1:] = mfcc_media[1:] / (np.linalg.norm(mfcc_media[1:]) + 1e-8)

    # Ordenadas por banda cepstral para preservar vecindad local en Conv1D
    for i in range(n_mfcc_espanol):
        idx = i + 1
        if idx >= 2:
            fila[f"mfcc_norm_media_{idx}"] = float(mfcc_forma_norm[i])
        iqr_m = np.percentile(mfcc[i], 75) - np.percentile(mfcc[i], 25)
        fila[f"mfcc_log_iqr_{idx}"] = _log1p_pos(iqr_m)
        fila[f"mfcc_log_d1_std_{idx}"] = _log1p_pos(np.std(d1_mfcc[i]))

    # ---------------- 2. LPC -> LPCC (envolvente de tracto vocal + dinámica) ----------------
    ventanas = []
    ventana_hamming = np.hamming(win_length)
    for inicio in range(0, len(y_pre) - win_length + 1, hop_length):
        v = y_pre[inicio : inicio + win_length]
        if np.sqrt(np.mean(v ** 2)) >= 1e-4:
            ventanas.append(v * ventana_hamming)

    lpcc_por_ventana = []
    for v in ventanas:
        try:
            coefs = librosa.lpc(v.astype(np.float64), order=orden_lpc)
            if np.all(np.isfinite(coefs)):
                lpcc_por_ventana.append(lpc_a_lpcc(coefs[1:], num_cep=n_lpcc))
        except Exception:
            continue

    if len(lpcc_por_ventana) >= 4:
        mat_lpcc = np.array(lpcc_por_ventana, dtype=np.float64).T  # (n_lpcc, T)
        ancho_l = _ancho_delta_seguro(mat_lpcc.shape[1])
        d1_lpcc = (
            librosa.feature.delta(mat_lpcc, order=1, width=ancho_l)
            if mat_lpcc.shape[1] >= 3
            else np.diff(mat_lpcc, axis=1, prepend=mat_lpcc[:, :1])
        )
        lpcc_media = np.mean(mat_lpcc, axis=1)
        lpcc_media_norm = lpcc_media / (np.linalg.norm(lpcc_media) + 1e-8)

        for i in range(n_lpcc):
            idx = i + 1
            iqr_l = np.percentile(mat_lpcc[i], 75) - np.percentile(mat_lpcc[i], 25)
            fila[f"lpc_cep_media_{idx}"] = float(lpcc_media_norm[i])
            fila[f"lpc_cep_log_iqr_{idx}"] = _log1p_pos(iqr_l)
            fila[f"lpc_cep_log_d1_std_{idx}"] = _log1p_pos(np.std(d1_lpcc[i]))
    else:
        for idx in range(1, n_lpcc + 1):
            fila[f"lpc_cep_media_{idx}"] = 0.0
            fila[f"lpc_cep_log_iqr_{idx}"] = 0.0
            fila[f"lpc_cep_log_d1_std_{idx}"] = 0.0

    # ---------------- 3. PROSODIA EN SEMITONOS (invariante al tono base de la actriz) ----------------
    y_orig_trim, _ = librosa.effects.trim(audio_original.astype(np.float32), top_db=25)
    if len(y_orig_trim) < int(sr_original * 0.1):
        y_orig_trim = audio_original
    y_orig_norm = (
        y_orig_trim.astype(np.float64)
        / (np.sqrt(np.mean(y_orig_trim.astype(np.float64) ** 2)) + 1e-8)
        * 0.05
    )

    sonido = parselmouth.Sound(y_orig_norm, sampling_frequency=sr_original)
    pitch = call(sonido, "To Pitch", 0.01, 75, 500)
    f0_tramas = np.asarray(pitch.selected_array["frequency"], dtype=float)
    f0_validas = f0_tramas[np.isfinite(f0_tramas) & (f0_tramas > 0)]

    if f0_validas.size < 4:
        f0_pyin, _, _ = librosa.pyin(
            y_act_norm, fmin=75, fmax=500, sr=sr, frame_length=1024, hop_length=hop_length
        )
        f0_validas = f0_pyin[np.isfinite(f0_pyin) & (f0_pyin > 0)]

    if f0_validas.size >= 4:
        st = 12.0 * np.log2(f0_validas / 100.0)
        st_rel = st - np.median(st)
        d_st = np.diff(st_rel)
        fila["f0_log_desviacion"] = _log1p_pos(np.std(f0_validas))
        fila["f0_st_log_std"] = _log1p_pos(np.std(st_rel))
        fila["f0_st_log_iqr"] = _log1p_pos(
            np.percentile(st_rel, 75) - np.percentile(st_rel, 25)
        )
        fila["f0_st_p90"] = float(np.percentile(st_rel, 90))
        fila["f0_st_p10"] = float(np.percentile(st_rel, 10))
        fila["f0_st_rango"] = float(
            np.percentile(st_rel, 90) - np.percentile(st_rel, 10)
        )
        fila["f0_st_skew"] = float(
            np.clip(np.mean((st_rel / (np.std(st_rel) + 1e-6)) ** 3), -4.0, 4.0)
        )
        fila["f0_log_vel_media"] = _log1p_pos(np.mean(np.abs(d_st)))
        fila["f0_log_vel_p90"] = _log1p_pos(np.percentile(np.abs(d_st), 90))
        fila["f0_voiced_frac"] = float(f0_validas.size / max(len(f0_tramas), 1))
    else:
        for clave in (
            "f0_log_desviacion",
            "f0_st_log_std",
            "f0_st_log_iqr",
            "f0_st_p90",
            "f0_st_p10",
            "f0_st_rango",
            "f0_st_skew",
            "f0_log_vel_media",
            "f0_log_vel_p90",
            "f0_voiced_frac",
        ):
            fila[clave] = 0.0

    # ---------------- 4. DINÁMICA DE ENERGÍA, ATAQUE Y RITMO ----------------
    rms_tramas = librosa.feature.rms(
        y=y_norm, frame_length=win_length, hop_length=hop_length
    )[0]
    rms_db = 20.0 * np.log10(np.maximum(rms_tramas, 1e-5))
    d_rms_db = np.diff(rms_db) if len(rms_db) > 1 else np.array([0.0])
    ataques = d_rms_db[d_rms_db > 0]

    fila["rms_log_desviacion"] = _log1p_pos(np.std(rms_tramas))
    fila["rms_db_log_std"] = _log1p_pos(np.std(rms_db))
    fila["rms_db_log_iqr"] = _log1p_pos(
        np.percentile(rms_db, 75) - np.percentile(rms_db, 25)
    )
    fila["rms_log_attack_mean"] = (
        _log1p_pos(np.mean(ataques)) if ataques.size > 0 else 0.0
    )
    fila["rms_log_attack_p90"] = (
        _log1p_pos(np.percentile(ataques, 90)) if ataques.size > 0 else 0.0
    )
    factor_cresta = np.max(np.abs(y_act_norm)) / (
        np.sqrt(np.mean(y_act_norm ** 2)) + 1e-8
    )
    fila["log_crest_factor"] = _log1p_pos(factor_cresta)
    fila["log_duracion_activa"] = _log1p_pos(duracion_activa)
    fila["voiced_time_ratio"] = float(proporcion_activa)
    fila["log_pause_rate"] = _log1p_pos(tasa_pausas)

    # ---------------- 5. ESFUERZO VOCAL Y FLUJO ESPECTRAL ----------------
    zcr = librosa.feature.zero_crossing_rate(
        y=y_act_norm, frame_length=win_length, hop_length=hop_length
    )[0]
    centroide = librosa.feature.spectral_centroid(
        y=y_act_norm, sr=sr, n_fft=n_fft, win_length=win_length, hop_length=hop_length
    )[0]
    fila["zcr_activa"] = float(np.mean(zcr))
    fila["zcr_log_std"] = _log1p_pos(np.std(zcr))
    fila["centroide_log_desviacion"] = _log1p_pos(np.std(centroide))
    fila["centroide_log_cv"] = _log1p_pos(
        np.std(centroide) / (np.mean(centroide) + 1e-8)
    )

    espectro = (
        np.abs(
            librosa.stft(
                y_act_norm, n_fft=n_fft, win_length=win_length, hop_length=hop_length
            )
        )
        ** 2
    )
    frecuencias = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    espectro_norm = espectro / (np.sum(espectro, axis=0, keepdims=True) + 1e-10)
    flujo = (
        np.sqrt(np.sum(np.diff(espectro_norm, axis=1) ** 2, axis=0))
        if espectro.shape[1] > 1
        else np.array([0.0])
    )
    fila["spectral_flux_log_media"] = _log1p_pos(np.mean(flujo))
    fila["spectral_flux_log_std"] = _log1p_pos(np.std(flujo))
    fila["spectral_flux_log_p90"] = _log1p_pos(np.percentile(flujo, 90))

    energia_baja = np.sum(espectro[(frecuencias >= 70) & (frecuencias < 400), :], axis=0) + 1e-10
    energia_media = np.sum(espectro[(frecuencias >= 400) & (frecuencias < 2000), :], axis=0) + 1e-10
    energia_alta = np.sum(espectro[(frecuencias >= 2000) & (frecuencias <= 5000), :], axis=0) + 1e-10
    rel_media_baja = 10.0 * np.log10(energia_media / energia_baja)
    rel_alta_baja = 10.0 * np.log10(energia_alta / energia_baja)

    fila["effort_mid_low_log_std"] = _log1p_pos(np.std(rel_media_baja))
    fila["effort_high_low_log_std"] = _log1p_pos(np.std(rel_alta_baja))
    fila["effort_mid_low_log_iqr"] = _log1p_pos(
        np.percentile(rel_media_baja, 75) - np.percentile(rel_media_baja, 25)
    )

    # ---------------- 6. CALIDAD DE VOZ (JITTER, SHIMMER, HNR) ----------------
    try:
        point_process = call(sonido, "To PointProcess (periodic, cc)", 75, 450)
        jitter_local = call(
            point_process, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3
        )
        shimmer_local = call(
            [sonido, point_process],
            "Get shimmer (local)",
            0, 0, 0.0001, 0.02, 1.3, 1.6,
        )
        harmonicity = call(sonido, "To Harmonicity (cc)", 0.01, 75, 0.1, 1.0)
        hnr_std = call(harmonicity, "Get standard deviation", 0, 0)
    except Exception:
        jitter_local, shimmer_local, hnr_std = 0.0, 0.0, 0.0

    fila["log_jitter"] = _log1p_pos(jitter_local) if np.isfinite(jitter_local) else 0.0
    fila["log_shimmer"] = _log1p_pos(shimmer_local) if np.isfinite(shimmer_local) else 0.0
    fila["hnr_log_std"] = _log1p_pos(hnr_std) if np.isfinite(hnr_std) else 0.0

    return fila


# ============================================================
# 4. GENERAR CSV DE CARACTERÍSTICAS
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

    archivos = sorted(RUTA_AUDIOS_ACTIVA.rglob("*.wav"))
    print(f"Fuente activa: {FUENTE_DATOS} ({RUTA_AUDIOS_ACTIVA})")
    print(f"Audios WAV encontrados: {len(archivos)}")

    procesados = 0
    for ruta in archivos:
        identificadores = obtener_identificadores_audio(ruta)
        if identificadores is None:
            continue

        actor_codigo, emocion_codigo, emocion = identificadores
        try:
            caracteristicas = extraer_caracteristicas_audio(str(ruta))
            caracteristicas["archivo"] = ruta.name
            caracteristicas["actor"] = actor_codigo
            caracteristicas["emocion_codigo"] = emocion_codigo
            caracteristicas["emocion"] = emocion
            registros.append(caracteristicas)
            procesados += 1
            if procesados % 100 == 0:
                print(f"Procesados {procesados} audios válidos...")
        except Exception as e:
            errores.append({"archivo": ruta.name, "error": str(e)})
            print(f"Error en {ruta.name}: {e}")

    df = pd.DataFrame(registros)
    if df.empty:
        print("No se procesaron audios. Revisa la ruta y los filtros.")
        return df

    columnas_id = ["archivo", "actor", "emocion_codigo", "emocion"]
    otras_columnas = [c for c in df.columns if c not in columnas_id]
    df = df[columnas_id + otras_columnas]

    df.to_csv(RUTA_CSV_ACTIVA, index=False, encoding="utf-8-sig")

    print("\n===== PROCESAMIENTO FINALIZADO =====")
    print(f"Audios WAV totales: {len(archivos)}")
    print(f"Audios procesados (4 emociones): {len(df)}")
    print(f"Audios con errores: {len(errores)}")
    print(f"Total de características numéricas: {len(otras_columnas)}")
    print(f"CSV generado: {RUTA_CSV_ACTIVA}")
    print("\nDistribución de emociones:")
    print(df["emocion"].value_counts())

    if errores:
        pd.DataFrame(errores).to_csv(
            "errores_procesamiento.csv", index=False, encoding="utf-8-sig"
        )
        print("\nSe generó errores_procesamiento.csv")

    return df


if __name__ == "__main__":
    generar_csv_ravdess()
