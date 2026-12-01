"""Clasificación de emociones mediante vecinos más cercanos en subespacio discriminante regularizado."""

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from mlp import RUTA_CSV_OG, RUTA_CSV_MFCC, RUTA_CSV_LPC
from modelos_clasicos import ejecutar_pipeline, resolver_rutas_cli

# Ruta por defecto al ejecutar `python knn.py` sin argumentos (acepta ALL, MFCC, LPC o TODOS).
RUTA_CSV = RUTA_CSV_OG

# Hiperparámetros seleccionados exclusivamente mediante validación cruzada
# dejando una actriz fuera (LOGO-CV sobre las 13 actrices de desarrollo),
# sin consultar jamás el conjunto de prueba, priorizando macro-F1, balance de
# predicciones entre las 4 emociones y pesos uniformes para evitar memorización.
CONFIGURACIONES_KNN = {
    RUTA_CSV_OG: {
        "k_caracteristicas": 50,
        "shrinkage_lda": "auto",
        "n_neighbors": 27,
        "weights": "uniform",
        "metric": "euclidean",
    },
    RUTA_CSV_MFCC: {
        "k_caracteristicas": "all",
        "shrinkage_lda": 0.6,
        "n_neighbors": 35,
        "weights": "uniform",
        "metric": "euclidean",
    },
    RUTA_CSV_LPC: {
        "k_caracteristicas": "all",
        "shrinkage_lda": 0.4,
        "n_neighbors": 19,
        "weights": "uniform",
        "metric": "euclidean",
    },
}


def crear_entrenador_knn(ruta_activa):
    def entrenar_modelo(x, y):
        if ruta_activa not in CONFIGURACIONES_KNN:
            raise ValueError(f"No hay configuración KNN para: {ruta_activa}")

        cfg = CONFIGURACIONES_KNN[ruta_activa]
        k_sel = (
            "all"
            if cfg["k_caracteristicas"] == "all"
            else min(int(cfg["k_caracteristicas"]), x.shape[1])
        )

        modelo = Pipeline(
            [
                ("seleccion", SelectKBest(score_func=f_classif, k=k_sel)),
                (
                    "lda",
                    LinearDiscriminantAnalysis(
                        solver="eigen", shrinkage=cfg["shrinkage_lda"]
                    ),
                ),
                (
                    "knn",
                    KNeighborsClassifier(
                        n_neighbors=cfg["n_neighbors"],
                        weights=cfg["weights"],
                        metric=cfg["metric"],
                        algorithm="auto",
                        leaf_size=30,
                    ),
                ),
            ]
        )
        modelo.fit(x, y)
        print(f"Vector KNN: {ruta_activa}")
        print(f"Configuración KNN validada por actriz: {cfg}")
        return modelo

    return entrenar_modelo


def entrenar_modelo(x, y):
    return crear_entrenador_knn(RUTA_CSV)(x, y)


def predecir(modelo, x):
    return modelo.predict(x)


if __name__ == "__main__":
    for ruta_ejecucion in resolver_rutas_cli(RUTA_CSV):
        RUTA_CSV = ruta_ejecucion
        ejecutar_pipeline(
            "KNN", crear_entrenador_knn(ruta_ejecucion), predecir, ruta_ejecucion
        )
