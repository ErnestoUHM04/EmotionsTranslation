from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import joblib
import keras
import numpy as np


BASE_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = BASE_DIR if (BASE_DIR / "models").exists() else (BASE_DIR / "EmotionsTranslation-main")
MODELS_DIR = PROJECT_DIR / "models"
MODELS_ESPANOL_DIR = PROJECT_DIR / "models_prueba"
RAVDESS_DIR = PROJECT_DIR / "RAVDESS" / "Audio_Speech_Actors_01-24"
AUDIO_ESPANOL_DIR = PROJECT_DIR / "audio_espanol"
OUTPUT_BASE_DIR = PROJECT_DIR / "output_base"
OUTPUT_BASE_ESPANOL_DIR = PROJECT_DIR / "output_base_espanol"
ORACIONES_PATH = PROJECT_DIR / "oraciones.txt"

EMOCION_CODIGOS = {
    "01": "Neutral",
    "03": "Felicidad",
    "04": "Tristeza",
    "05": "Enojo",
}

EMOCIONES_ESPANOL = {
    "NEUTRALIDAD": "Neutral",
    "FELICIDAD": "Felicidad",
    "TRISTEZA": "Tristeza",
    "ENOJO": "Enojo",
}

# Actrices reservadas exclusivamente para prueba en el entrenamiento (SEMILLA_DIVISION=42)
ACTRICES_PRUEBA_ESPANOL = {"01", "02", "06", "16"}

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]|\r")


def _limpiar_ansi(texto: str) -> str:
    return ANSI_RE.sub("", texto)


def _parsear_salida(ruta_salida: Path) -> dict[str, Any]:
    resumen: dict[str, Any] = {
        "test_accuracy": None,
        "val_accuracy": None,
        "test_loss": None,
        "macro_f1": None,
        "weighted_f1": None,
        "per_class": {},
        "raw_excerpt": "",
    }
    if not ruta_salida.exists():
        return resumen

    texto = _limpiar_ansi(ruta_salida.read_text(encoding="utf-8", errors="replace"))

    m_test = re.search(r"Exactitud en prueba:\s*([0-9.]+)", texto)
    if m_test:
        resumen["test_accuracy"] = float(m_test.group(1))

    m_val = re.search(r"Exactitud en validación:\s*([0-9.]+)", texto)
    if m_val:
        resumen["val_accuracy"] = float(m_val.group(1))

    m_loss = re.search(r"Pérdida en prueba:\s*([0-9.]+)", texto)
    if m_loss:
        resumen["test_loss"] = float(m_loss.group(1))

    m_macro = re.search(r"macro avg\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)", texto)
    if m_macro:
        resumen["macro_f1"] = float(m_macro.group(3))

    m_weighted = re.search(r"weighted avg\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)", texto)
    if m_weighted:
        resumen["weighted_f1"] = float(m_weighted.group(3))

    rep_idx = texto.find("REPORTE DE CLASIFICACIÓN")
    rep_texto = texto[rep_idx:] if rep_idx != -1 else texto
    for clase in ("Neutral", "Felicidad", "Tristeza", "Enojo"):
        m_cls = re.search(
            rf"{clase}\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+(\d+)", rep_texto
        )
        if m_cls:
            resumen["per_class"][clase] = {
                "precision": float(m_cls.group(1)),
                "recall": float(m_cls.group(2)),
                "f1": float(m_cls.group(3)),
                "support": int(m_cls.group(4)),
            }

    idx = texto.find("MATRIZ DE CONFUSIÓN")
    if idx != -1:
        resumen["raw_excerpt"] = texto[idx:].strip()
    else:
        resumen["raw_excerpt"] = texto[-1200:].strip()

    return resumen


class ModelRegistry:
    def __init__(self, models_dir: Path | None = None, corpus_key: str = "espanol") -> None:
        self.models_dir = models_dir if models_dir is not None else MODELS_ESPANOL_DIR
        self.corpus_key = corpus_key
        self._catalog: dict[str, dict[str, Any]] = {}
        self._loaded: dict[str, dict[str, Any]] = {}
        self.scan_models()

    def scan_models(self) -> None:
        self._catalog.clear()
        if not self.models_dir.exists():
            return

        by_pair: dict[tuple[str, str], Path] = {}
        for folder in sorted(self.models_dir.iterdir()):
            if not folder.is_dir():
                continue
            parts = folder.name.split("_")
            if len(parts) < 3:
                continue
            by_pair[(parts[0], parts[1])] = folder

        for (model_type, vector_type), folder in sorted(by_pair.items()):
            name = folder.name
            date_str = name.split("_")[2]
            meta_path = folder / f"{name}_metadatos.json"
            scaler_path = folder / f"{name}_escalador.pkl"
            cm_path = folder / f"{name}_matriz_confusion.png"
            out_path = folder / f"{name}_salida.txt"

            keras_path = folder / f"{name}.keras"
            pkl_path = folder / f"{name}.pkl"
            if keras_path.exists():
                model_path, fmt = keras_path, "keras"
            elif pkl_path.exists():
                model_path, fmt = pkl_path, "pkl"
            else:
                continue

            if not meta_path.exists() or not scaler_path.exists():
                continue

            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            metrics = _parsear_salida(out_path)

            self._catalog[name] = {
                "id": name,
                "corpus": self.corpus_key,
                "model_type": model_type,
                "vector_type": vector_type,
                "date": date_str,
                "format": fmt,
                "num_features": len(meta.get("caracteristicas", [])),
                "classes": meta.get("clases", ["Neutral", "Felicidad", "Tristeza", "Enojo"]),
                "features": meta.get("caracteristicas", []),
                "model_path": str(model_path),
                "scaler_path": str(scaler_path),
                "confusion_matrix_url": (
                    f"/api/models/{name}/confusion-matrix?corpus={self.corpus_key}"
                    if cm_path.exists()
                    else None
                ),
                "confusion_matrix_path": str(cm_path) if cm_path.exists() else None,
                "metrics": metrics,
            }

    def list_models(self) -> list[dict[str, Any]]:
        result = []
        for item in self._catalog.values():
            result.append({
                "id": item["id"],
                "corpus": item["corpus"],
                "model_type": item["model_type"],
                "vector_type": item["vector_type"],
                "date": item["date"],
                "format": item["format"],
                "num_features": item["num_features"],
                "classes": item["classes"],
                "confusion_matrix_url": item["confusion_matrix_url"],
                "metrics": item["metrics"],
            })
        return result

    def resolve_model_id(self, model_type: str, vector_type: str) -> str:
        prefix = f"{model_type.upper()}_{vector_type.upper()}_"
        for item in self._catalog.values():
            if item["id"].startswith(prefix):
                return item["id"]
        raise KeyError(f"Modelo no encontrado para {model_type} + {vector_type} ({self.corpus_key})")

    def get_model_info(self, model_id: str) -> dict[str, Any] | None:
        return self._catalog.get(model_id)

    def _load_bundle(self, model_id: str) -> dict[str, Any]:
        if model_id in self._loaded:
            return self._loaded[model_id]

        info = self._catalog.get(model_id)
        if not info:
            raise KeyError(f"Modelo no encontrado: {model_id}")

        scaler = joblib.load(info["scaler_path"])
        if info["format"] == "keras":
            model = keras.models.load_model(info["model_path"])
        else:
            model = joblib.load(info["model_path"])

        bundle = {"info": info, "model": model, "scaler": scaler}
        self._loaded[model_id] = bundle
        return bundle

    def predict_with_model(self, model_id: str, feature_dict: dict[str, float]) -> dict[str, Any]:
        bundle = self._load_bundle(model_id)
        info = bundle["info"]
        model = bundle["model"]
        scaler = bundle["scaler"]

        ordered_cols = info["features"]
        classes = info["classes"]

        x = np.array([[float(feature_dict.get(col, 0.0)) for col in ordered_cols]], dtype=np.float32)
        x_scaled = scaler.transform(x)

        model_type = info["model_type"]

        if model_type == "CNN":
            probs = np.asarray(model(x_scaled[..., None], training=False))[0]
        elif model_type == "MLP":
            probs = np.asarray(model(x_scaled, training=False))[0]
        elif model_type == "KNN":
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(x_scaled)[0]
            else:
                pred = int(model.predict(x_scaled)[0])
                probs = np.zeros(len(classes), dtype=np.float64)
                probs[pred] = 1.0
        elif model_type == "GMM":
            scores = np.array(
                [
                    float(mezcla.score_samples(x_scaled)[0]) + float(prior)
                    for mezcla, prior in zip(model["modelos"], model["log_priores"])
                ],
                dtype=np.float64,
            )
            shifted = scores - np.max(scores)
            exps = np.exp(np.clip(shifted, -50, 0))
            probs = exps / np.sum(exps)
        else:
            raise ValueError(f"Tipo de modelo no soportado: {model_type}")

        probs = np.asarray(probs, dtype=np.float64)
        total = float(np.sum(probs))
        if total > 0:
            probs = probs / total

        pred_idx = int(np.argmax(probs))
        probabilities = {cls: round(float(probs[i]), 4) for i, cls in enumerate(classes)}

        return {
            "model_id": model_id,
            "corpus": self.corpus_key,
            "model_type": model_type,
            "vector_type": info["vector_type"],
            "predicted_emotion": classes[pred_idx],
            "confidence": round(float(probs[pred_idx]), 4),
            "probabilities": probabilities,
            "test_accuracy": info["metrics"].get("test_accuracy"),
        }

    def predict_ensemble(self, vector_type: str, feature_dict: dict[str, float]) -> dict[str, Any]:
        vtype = vector_type.upper()
        results = []
        for mtype in ("CNN", "MLP", "KNN", "GMM"):
            try:
                mid = self.resolve_model_id(mtype, vtype)
                results.append(self.predict_with_model(mid, feature_dict))
            except KeyError:
                continue

        if not results:
            raise ValueError(f"No se encontraron modelos para el vector {vtype} ({self.corpus_key})")

        classes = ["Neutral", "Felicidad", "Tristeza", "Enojo"]
        avg_probs = {
            cls: round(float(np.mean([r["probabilities"][cls] for r in results])), 4)
            for cls in classes
        }
        best_cls = max(avg_probs, key=avg_probs.get)
        return {
            "corpus": self.corpus_key,
            "vector_type": vtype,
            "consensus_emotion": best_cls,
            "consensus_confidence": avg_probs[best_cls],
            "consensus_probabilities": avg_probs,
            "models": results,
        }


def list_espanol_samples(limit_per_emotion: int = 8) -> list[dict[str, str]]:
    """Lista audios de prueba en español (priorizando las 4 actrices reservadas de prueba)."""
    if not AUDIO_ESPANOL_DIR.exists():
        return []

    candidatos_prueba: dict[str, list[Path]] = {e: [] for e in EMOCIONES_ESPANOL.values()}
    candidatos_otros: dict[str, list[Path]] = {e: [] for e in EMOCIONES_ESPANOL.values()}

    for wav in sorted(AUDIO_ESPANOL_DIR.rglob("*.wav")):
        partes = wav.stem.split("_")
        if len(partes) != 3:
            continue
        actriz_cod, emo_raw, frase_cod = partes
        if not actriz_cod.startswith("ACTRIZ") or emo_raw not in EMOCIONES_ESPANOL:
            continue
        emocion = EMOCIONES_ESPANOL[emo_raw]
        num_actriz = actriz_cod.replace("ACTRIZ", "")
        if num_actriz in ACTRICES_PRUEBA_ESPANOL:
            candidatos_prueba[emocion].append(wav)
        else:
            candidatos_otros[emocion].append(wav)

    samples: list[dict[str, str]] = []
    for emocion in ("Neutral", "Felicidad", "Tristeza", "Enojo"):
        pool = candidatos_prueba[emocion] if candidatos_prueba[emocion] else candidatos_otros[emocion]
        if not pool:
            continue
        # Distribuir equitativamente entre las actrices de prueba (p. ej. 2 audios por actriz)
        por_actriz: dict[str, list[Path]] = {}
        for wav in pool:
            act = wav.stem.split("_")[0]
            por_actriz.setdefault(act, []).append(wav)

        elegidos: list[Path] = []
        ronda = 0
        while len(elegidos) < limit_per_emotion:
            agregado = False
            for act in sorted(por_actriz.keys()):
                lista_act = por_actriz[act]
                if ronda < len(lista_act):
                    elegidos.append(lista_act[ronda])
                    agregado = True
                    if len(elegidos) >= limit_per_emotion:
                        break
            if not agregado:
                break
            ronda += 1

        for wav in elegidos:
            actriz_cod, _, frase_cod = wav.stem.split("_")
            num_actriz = actriz_cod.replace("ACTRIZ", "")
            rel = wav.relative_to(AUDIO_ESPANOL_DIR).as_posix()
            etiqueta_split = "Prueba" if num_actriz in ACTRICES_PRUEBA_ESPANOL else "Corpus"
            samples.append({
                "id": rel,
                "filename": wav.name,
                "actor": f"Actriz {num_actriz}",
                "emotion": emocion,
                "detail": f"Frase {frase_cod} · {etiqueta_split}",
                "corpus": "espanol",
            })

    return samples


def list_ravdess_samples(limit_per_emotion: int = 8) -> list[dict[str, str]]:
    if not RAVDESS_DIR.exists():
        return []
    counts: dict[str, int] = {e: 0 for e in EMOCION_CODIGOS.values()}
    samples: list[dict[str, str]] = []
    for wav in sorted(RAVDESS_DIR.rglob("*.wav")):
        partes = wav.stem.split("-")
        if len(partes) != 7:
            continue
        emo_code, actor = partes[2], partes[6]
        if emo_code not in EMOCION_CODIGOS or int(actor) % 2 != 0:
            continue
        emocion = EMOCION_CODIGOS[emo_code]
        if counts[emocion] >= limit_per_emotion:
            continue
        counts[emocion] += 1
        rel = wav.relative_to(RAVDESS_DIR).as_posix()
        intensidad = "Normal" if partes[3] == "01" else "Fuerte"
        samples.append({
            "id": rel,
            "filename": wav.name,
            "actor": f"Actriz {actor}",
            "emotion": emocion,
            "intensity": intensidad,
            "detail": f"Intensidad {intensidad}",
            "corpus": "ravdess",
        })
    return samples


def read_oraciones() -> dict[str, list[str]]:
    if not ORACIONES_PATH.exists():
        return {}
    lines = ORACIONES_PATH.read_text(encoding="utf-8", errors="replace").splitlines()
    sections: dict[str, list[str]] = {}
    current = "General"
    for raw in lines:
        line = raw.strip()
        if not line or line.lower().startswith("oraciones por"):
            continue
        if re.match(r"^\d+\.", line):
            cleaned = re.sub(r"^\d+\.\s*", "", line).strip()
            sections.setdefault(current, []).append(cleaned)
        else:
            current = line.rstrip(":")
            sections.setdefault(current, [])
    return {k: v for k, v in sections.items() if v}


def list_output_base_assets(corpus: str = "espanol") -> list[dict[str, str]]:
    key = (corpus or "espanol").strip().lower()
    base_dir = OUTPUT_BASE_ESPANOL_DIR if key == "espanol" and OUTPUT_BASE_ESPANOL_DIR.exists() else OUTPUT_BASE_DIR
    if not base_dir.exists():
        return []
    assets = []
    for f in sorted(base_dir.iterdir()):
        if f.suffix.lower() in {".png", ".jpg", ".jpeg"}:
            assets.append({"name": f.name, "url": f"/api/corpus/asset/{f.name}?corpus={key}"})
    return assets
