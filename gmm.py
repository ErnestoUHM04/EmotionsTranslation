"""Clasificación supervisada mediante mezclas gaussianas sobre subespacio discriminante compartido."""

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline

from mlp import CLASES, RUTA_CSV_OG, RUTA_CSV_MFCC, RUTA_CSV_LPC
from modelos_clasicos import ejecutar_pipeline, resolver_rutas_cli

# Ruta por defecto al ejecutar `python gmm.py` sin argumentos (acepta ALL, MFCC, LPC o TODOS).
RUTA_CSV = RUTA_CSV_OG

# Configuraciones seleccionadas mediante validación cruzada dejando una actriz fuera
# (LOGO-CV sobre las 13 actrices de desarrollo), sin consultar el conjunto de prueba.
# La proyección lineal compartida (SelectKBest + Shrinkage LDA) iguala la covarianza
# intra-clase por hablante/micrófono antes de ajustar la mezcla gaussiana de cada emoción,
# evitando el colapso de clases por sesgo de determinante y el sobreajuste en alta dimensión.
CONFIGURACIONES_GMM = {
    RUTA_CSV_OG: {
        "k_caracteristicas": 45,
        "shrinkage_lda": 0.5,
        "n_components": 1,
        "covariance_type": "full",
        "reg_covar": 0.4,
        "init_params": "random_from_data",
    },
    RUTA_CSV_MFCC: {
        "k_caracteristicas": "all",
        "shrinkage_lda": 0.5,
        "n_components": 2,
        "covariance_type": "diag",
        "reg_covar": 0.4,
        "init_params": "random_from_data",
    },
    RUTA_CSV_LPC: {
        "k_caracteristicas": "all",
        "shrinkage_lda": 0.5,
        "n_components": 2,
        "covariance_type": "diag",
        "reg_covar": 0.4,
        "init_params": "random_from_data",
    },
}
SEMILLA_GMM = 42


def crear_entrenador_gmm(ruta_activa):
    def entrenar_modelo(x, y):
        if ruta_activa not in CONFIGURACIONES_GMM:
            raise ValueError(f"No hay configuración GMM para: {ruta_activa}")

        cfg = CONFIGURACIONES_GMM[ruta_activa]
        k_sel = (
            "all"
            if cfg["k_caracteristicas"] == "all"
            else min(int(cfg["k_caracteristicas"]), x.shape[1])
        )

        # La transformación lineal es idéntica para las cuatro clases para que las
        # log-verosimilitudes `score_samples(x)` sean directamente comparables.
        proyeccion = Pipeline(
            [
                ("seleccion", SelectKBest(score_func=f_classif, k=k_sel)),
                (
                    "lda",
                    LinearDiscriminantAnalysis(
                        solver="eigen", shrinkage=cfg["shrinkage_lda"]
                    ),
                ),
            ]
        )
        z_entrenamiento = proyeccion.fit_transform(x, y)

        modelos = []
        log_priores = []
        for indice, emocion in enumerate(CLASES):
            muestras = z_entrenamiento[y == indice]
            if len(muestras) < 2:
                raise ValueError(f"Se necesitan al menos dos muestras para {emocion}.")

            mezcla = GaussianMixture(
                n_components=cfg["n_components"],
                covariance_type=cfg["covariance_type"],
                reg_covar=cfg["reg_covar"],
                init_params=cfg["init_params"],
                tol=1e-3,
                max_iter=300,
                n_init=5,
                random_state=SEMILLA_GMM,
            )
            mezcla.fit(muestras)
            if not mezcla.converged_:
                raise RuntimeError(f"El GMM de {emocion} no convergió.")

            tuberia_clase = Pipeline(
                [("proyeccion", proyeccion), ("gmm", mezcla)]
            )
            modelos.append(tuberia_clase)
            log_priores.append(float(np.log(len(muestras) / len(y))))
            print(
                f"GMM {emocion}: {len(muestras)} muestras, "
                f"{mezcla.n_components} componentes ({mezcla.covariance_type}, "
                f"reg={cfg['reg_covar']}), {mezcla.n_iter_} iteraciones, "
                f"prior={len(muestras) / len(y):.4f}"
            )

        return {
            "modelos": modelos,
            "log_priores": np.array(log_priores),
            "clases": list(CLASES),
            "parametros": {
                **cfg,
                "tol": 1e-3,
                "max_iter": 300,
                "n_init": 5,
                "random_state": SEMILLA_GMM,
            },
        }

    return entrenar_modelo


def entrenar_modelo(x, y):
    return crear_entrenador_gmm(RUTA_CSV)(x, y)


def predecir(modelo, x):
    """Selecciona la clase con mayor log-verosimilitud más log-prior."""
    puntuaciones = np.column_stack(
        [
            mezcla.score_samples(x) + prior
            for mezcla, prior in zip(modelo["modelos"], modelo["log_priores"])
        ]
    )
    return np.argmax(puntuaciones, axis=1)


if __name__ == "__main__":
    for ruta_ejecucion in resolver_rutas_cli(RUTA_CSV):
        RUTA_CSV = ruta_ejecucion
        ejecutar_pipeline(
            "GMM", crear_entrenador_gmm(ruta_ejecucion), predecir, ruta_ejecucion
        )
