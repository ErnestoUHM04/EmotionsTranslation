from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import librosa
import parselmouth
from parselmouth.praat import call
import soundfile as sf

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from Caracteristicas import extraer_caracteristicas_audio as extraer_caracteristicas_robustas


SR = 16000
DURACION_VENTANA = 0.025
DURACION_SALTO = 0.010
WIN_LENGTH = int(SR * DURACION_VENTANA)
HOP_LENGTH = int(SR * DURACION_SALTO)
N_FFT = 512
ORDEN_LPC = 16


def leer_audio(ruta: str) -> tuple[np.ndarray, int]:
    audio, sr_audio = librosa.load(ruta, sr=SR, mono=True)
    return audio, sr_audio


def leer_audio_original(ruta: str) -> tuple[np.ndarray, int]:
    audio_original, sr_original = sf.read(ruta)
    if audio_original.ndim > 1:
        audio_original = np.mean(audio_original, axis=1)
    audio_original = audio_original.astype(np.float64)
    return audio_original, sr_original


def extraer_lpc(audio: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ventanas = []
    valores_rms = []
    for inicio in range(0, len(audio) - WIN_LENGTH + 1, HOP_LENGTH):
        ventana = audio[inicio:inicio + WIN_LENGTH]
        rms = np.sqrt(np.mean(ventana ** 2))
        ventanas.append(ventana)
        valores_rms.append(rms)

    valores_rms = np.array(valores_rms)
    if len(valores_rms) == 0:
        return np.zeros(ORDEN_LPC), np.zeros(ORDEN_LPC)

    umbral_rms = max(0.10 * np.max(valores_rms), 1e-4)
    indices_activas = np.where(valores_rms >= umbral_rms)[0]
    ventana_hamming = np.hamming(WIN_LENGTH)

    coeficientes_por_ventana = []
    for indice in indices_activas:
        ventana_actual = ventanas[indice].astype(np.float64)
        ventana_ponderada = ventana_actual * ventana_hamming
        try:
            coeficientes = librosa.lpc(ventana_ponderada, order=ORDEN_LPC)
            if np.all(np.isfinite(coeficientes)):
                coeficientes_por_ventana.append(coeficientes[1:])
        except Exception:
            continue

    if not coeficientes_por_ventana:
        return np.zeros(ORDEN_LPC), np.zeros(ORDEN_LPC)

    matriz_lpc = np.array(coeficientes_por_ventana)
    return np.mean(matriz_lpc, axis=0), np.std(matriz_lpc, axis=0)


def extraer_mfcc(audio: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=SR,
        n_mfcc=16,
        n_fft=N_FFT,
        win_length=WIN_LENGTH,
        hop_length=HOP_LENGTH,
        n_mels=128,
    )
    return np.mean(mfcc, axis=1), np.std(mfcc, axis=1)


def extraer_f0(audio: np.ndarray) -> tuple[float, float]:
    f0, _, _ = librosa.pyin(
        audio,
        fmin=60,
        fmax=500,
        sr=SR,
        frame_length=2048,
        hop_length=HOP_LENGTH,
    )
    f0_validas = f0[np.isfinite(f0)]
    if f0_validas.size == 0:
        return float("nan"), float("nan")
    return float(np.mean(f0_validas)), float(np.std(f0_validas))


def extraer_rms(audio: np.ndarray) -> tuple[float, float]:
    rms = librosa.feature.rms(y=audio, frame_length=WIN_LENGTH, hop_length=HOP_LENGTH)
    return float(np.mean(rms)), float(np.std(rms))


def extraer_zcr(audio: np.ndarray) -> float:
    zcr = librosa.feature.zero_crossing_rate(
        y=audio, frame_length=WIN_LENGTH, hop_length=HOP_LENGTH
    )
    return float(np.mean(zcr))


def extraer_centroide(audio: np.ndarray) -> tuple[float, float]:
    centroide = librosa.feature.spectral_centroid(
        y=audio, sr=SR, n_fft=N_FFT, win_length=WIN_LENGTH, hop_length=HOP_LENGTH
    )
    return float(np.mean(centroide)), float(np.std(centroide))


def extraer_jitter_shimmer_hnr(audio: np.ndarray, sr_original: int) -> tuple[float, float, float]:
    sound = parselmouth.Sound(audio, sampling_frequency=sr_original)
    point_process = call(sound, "To PointProcess (periodic, cc)", 60, 400)
    jitter_local = call(point_process, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
    shimmer_local = call(
        [sound, point_process], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6
    )
    harmonicity = call(sound, "To Harmonicity (cc)", 0.01, 60, 0.1, 1.0)
    hnr = call(harmonicity, "Get mean", 0, 0)
    return float(jitter_local), float(shimmer_local), float(hnr)


def _agregar_vector(fila: dict[str, float], nombre: str, valores: np.ndarray) -> None:
    valores = np.asarray(valores).flatten()
    for i, valor in enumerate(valores, start=1):
        fila[f"{nombre}_{i}"] = float(valor)


def extraer_caracteristicas_audio(ruta_audio: str) -> dict:
    """Extrae tanto claves heredadas (UI/RAVDESS) como descriptores robustos (habla hispana)."""
    fila: dict[str, float] = {}
    audio_16000, _ = leer_audio(ruta_audio)
    audio_original, sr_original = leer_audio_original(ruta_audio)

    duracion = float(len(audio_16000) / SR) if len(audio_16000) > 0 else 0.0

    mfcc_prom, mfcc_std = extraer_mfcc(audio_16000)
    _agregar_vector(fila, "mfcc_media", mfcc_prom)
    _agregar_vector(fila, "mfcc_std", mfcc_std)

    lpc_prom, lpc_std = extraer_lpc(audio_16000)
    _agregar_vector(fila, "lpc_media", lpc_prom)
    _agregar_vector(fila, "lpc_std", lpc_std)

    f0_prom, f0_std = extraer_f0(audio_16000)
    fila["f0_promedio"] = f0_prom
    fila["f0_desviacion"] = f0_std

    rms_prom, rms_std = extraer_rms(audio_16000)
    fila["rms_promedio"] = rms_prom
    fila["rms_desviacion"] = rms_std

    fila["zcr"] = extraer_zcr(audio_16000)

    cent_prom, cent_std = extraer_centroide(audio_16000)
    fila["centroide_promedio"] = cent_prom
    fila["centroide_desviacion"] = cent_std

    try:
        jitter_raw, shimmer_raw, hnr_raw = extraer_jitter_shimmer_hnr(audio_original, sr_original)
    except Exception:
        jitter_raw, shimmer_raw, hnr_raw = float("nan"), float("nan"), float("nan")

    fila["jitter"] = jitter_raw
    fila["shimmer"] = shimmer_raw
    fila["hnr"] = hnr_raw

    try:
        robustas = extraer_caracteristicas_robustas(ruta_audio)
        fila.update(robustas)
    except Exception:
        pass

    n_puntos = 96
    if len(audio_16000) >= n_puntos:
        bloques = np.array_split(np.abs(audio_16000), n_puntos)
        envolvente = [float(np.max(b)) for b in bloques]
    else:
        envolvente = [0.0] * n_puntos
    max_env = max(envolvente) if envolvente else 1.0
    if max_env > 0:
        envolvente = [round(v / max_env, 4) for v in envolvente]

    advertencias = []
    fila_limpia: dict[str, float] = {}
    for k, v in fila.items():
        if not np.isfinite(v):
            advertencias.append(k)
            fila_limpia[k] = 0.0
        else:
            fila_limpia[k] = float(v)

    return {
        "features": fila_limpia,
        "duration_sec": round(duracion, 2),
        "sample_rate": int(sr_original),
        "waveform": envolvente,
        "warnings": advertencias,
    }
