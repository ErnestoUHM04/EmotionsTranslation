from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

from audio_features import extraer_caracteristicas_audio
from model_registry import (
    OUTPUT_BASE_DIR,
    RAVDESS_DIR,
    ModelRegistry,
    list_output_base_assets,
    list_ravdess_samples,
    read_oraciones,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
IS_PRODUCTION = os.environ.get("PRODUCTION", "").lower() in {"1", "true", "yes"}

app = FastAPI(title="BMW Purple Emotion Studio", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

registry = ModelRegistry()


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "models_count": len(registry.list_models()),
        "production": IS_PRODUCTION,
    }


@app.get("/api/models")
def get_models():
    return {"models": registry.list_models()}


@app.get("/api/models/{model_id}/confusion-matrix")
def get_confusion_matrix(model_id: str):
    info = registry.get_model_info(model_id)
    if not info or not info.get("confusion_matrix_path"):
        raise HTTPException(status_code=404, detail="Matriz de confusión no encontrada")
    return FileResponse(
        info["confusion_matrix_path"],
        media_type="image/png",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/ravdess/samples")
def get_ravdess_samples():
    if IS_PRODUCTION:
        return {"samples": [], "enabled": False}
    samples = list_ravdess_samples(limit_per_emotion=8)
    return {"samples": samples, "enabled": len(samples) > 0}


@app.get("/api/ravdess/audio/{sample_path:path}")
def get_ravdess_audio(sample_path: str):
    if IS_PRODUCTION:
        raise HTTPException(status_code=404, detail="Audios de entrenamiento deshabilitados en producción")
    target = (RAVDESS_DIR / sample_path).resolve()
    if not str(target).startswith(str(RAVDESS_DIR.resolve())) or not target.exists():
        raise HTTPException(status_code=404, detail="Audio RAVDESS no encontrado")
    return FileResponse(target, media_type="audio/wav")


@app.get("/api/oraciones")
def get_oraciones():
    return {"sections": read_oraciones()}


@app.get("/api/corpus/assets")
def get_corpus_assets():
    summary_text = ""
    salida = OUTPUT_BASE_DIR / "salida.txt"
    if salida.exists():
        summary_text = salida.read_text(encoding="utf-8", errors="replace")
    return {"assets": list_output_base_assets(), "summary": summary_text}


@app.get("/api/corpus/asset/{filename}")
def get_corpus_asset(filename: str):
    target = (OUTPUT_BASE_DIR / filename).resolve()
    if not str(target).startswith(str(OUTPUT_BASE_DIR.resolve())) or not target.exists():
        raise HTTPException(status_code=404, detail="Recurso no encontrado")
    return FileResponse(target, media_type="image/png")


def _build_prediction_response(
    source_name: str,
    extracted: dict[str, Any],
    model_type: str,
    vector_type: str,
    compare_all: bool,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    features = extracted["features"]
    try:
        model_id = registry.resolve_model_id(model_type, vector_type)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    primary = registry.predict_with_model(model_id, features)
    ensemble = registry.predict_ensemble(vector_type.upper(), features) if compare_all else None

    payload: dict[str, Any] = {
        "source": source_name,
        "primary": primary,
        "ensemble": ensemble,
        "audio": {
            "duration_sec": extracted["duration_sec"],
            "sample_rate": extracted["sample_rate"],
            "waveform": extracted["waveform"],
            "warnings": extracted["warnings"],
        },
        "features": {
            "f0_promedio": round(features.get("f0_promedio", 0.0), 2),
            "f0_desviacion": round(features.get("f0_desviacion", 0.0), 2),
            "rms_promedio": round(features.get("rms_promedio", 0.0), 5),
            "rms_desviacion": round(features.get("rms_desviacion", 0.0), 5),
            "zcr": round(features.get("zcr", 0.0), 5),
            "centroide_promedio": round(features.get("centroide_promedio", 0.0), 1),
            "centroide_desviacion": round(features.get("centroide_desviacion", 0.0), 1),
            "jitter": round(features.get("jitter", 0.0), 5),
            "shimmer": round(features.get("shimmer", 0.0), 5),
            "hnr": round(features.get("hnr", 0.0), 2),
            "mfcc_media": [round(features.get(f"mfcc_media_{i}", 0.0), 2) for i in range(1, 17)],
            "lpc_media": [round(features.get(f"lpc_media_{i}", 0.0), 3) for i in range(1, 17)],
        },
    }
    if extra:
        payload.update(extra)
    return payload


@app.post("/api/predict")
def predict_audio(
    file: UploadFile = File(...),
    model_type: str = Form("CNN"),
    vector_type: str = Form("ALL"),
    compare_all: bool = Form(True),
):
    suffix = Path(file.filename or "audio.wav").suffix or ".wav"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(file.file.read())
            tmp_path = tmp.name

        extracted = extraer_caracteristicas_audio(tmp_path)
        return JSONResponse(
            _build_prediction_response(
                file.filename or "grabacion.wav",
                extracted,
                model_type,
                vector_type,
                compare_all,
            )
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error analizando audio: {exc}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


@app.post("/api/predict-ravdess")
def predict_ravdess(
    sample_id: str = Form(...),
    model_type: str = Form("CNN"),
    vector_type: str = Form("ALL"),
    compare_all: bool = Form(True),
):
    if IS_PRODUCTION:
        raise HTTPException(status_code=404, detail="Audios de entrenamiento deshabilitados en producción")
    target = (RAVDESS_DIR / sample_id).resolve()
    if not str(target).startswith(str(RAVDESS_DIR.resolve())) or not target.exists():
        raise HTTPException(status_code=404, detail="Muestra RAVDESS no encontrada")

    try:
        extracted = extraer_caracteristicas_audio(str(target))
        partes = target.stem.split("-")
        real_emotion = {"01": "Neutral", "03": "Felicidad", "04": "Tristeza", "05": "Enojo"}.get(
            partes[2] if len(partes) > 2 else "", "Desconocida"
        )
        return JSONResponse(
            _build_prediction_response(
                target.name,
                extracted,
                model_type,
                vector_type,
                compare_all,
                extra={
                    "sample_id": sample_id,
                    "audio_url": f"/api/ravdess/audio/{sample_id}",
                    "real_emotion": real_emotion,
                },
            )
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error analizando muestra RAVDESS: {exc}")


app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")


if __name__ == "__main__":
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8000"))
    print(f"Iniciando BMW Purple Emotion Studio en http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="info")
