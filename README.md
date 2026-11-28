# Clasificación de emociones en voz

## Instalación

Desde la raíz del proyecto, con un entorno de Python 3.11 activado:

```bash
python -m pip install -r requirements.txt
```

Como recomendación usar CONDA

Las versiones de [requirements.txt](requirements.txt) corresponden al entorno de desarrollo con Python 3.11; no se ha verificado su instalación en todas las plataformas.

## Descripción

El proyecto extrae características acústicas del corpus [RAVDESS](https://zenodo.org/records/1188976) y compara cuatro clasificadores para reconocer **Neutral**, **Felicidad**, **Tristeza** y **Enojo** en grabaciones de actrices.

Ejecuta los comandos de este README desde la raíz del proyecto: las rutas de entrada y salida de los scripts son relativas al directorio de trabajo.

## Scripts y flujo de ejecución

### 1. Preparar y analizar los audios

```bash
python Base.py
```

[Base.py](Base.py) descarga el ZIP de RAVDESS si no existe, verifica y extrae el archivo, filtra los audios y muestra estadísticas y gráficas de emociones y duración. Guarda el registro y las figuras en `output_base/`.

**Importante:** el filtrado elimina del directorio de datos las carpetas de actores masculinos y los audios de emociones no seleccionadas. Haz una copia de seguridad antes de ejecutarlo si necesitas conservarlos. Al volver a ejecutar el script con un ZIP válido, se extrae de nuevo y pueden sobrescribirse archivos de la extracción.

El código espera encontrar los audios en `RAVDESS/Audio_Speech_Actors_01-24/Actor_XX/`. Si el ZIP no es válido, el script avisa y no lo descarga de nuevo automáticamente; revisa el archivo y la ubicación del corpus antes de continuar.

### 2. Extraer características

```bash
python Caracteristicas.py
```

[Caracteristicas.py](Caracteristicas.py) recorre los WAV de la ruta anterior y extrae MFCC, LPC, frecuencia fundamental, RMS, ZCR, centroide espectral, jitter, shimmer y HNR. Genera `caracteristicas_ravdess.csv` con los identificadores, la emoción y las características. Si ocurren errores durante el procesamiento de audios, los registra en `errores_procesamiento.csv`.

La entrada y la salida se configuran con `RUTA_RAVDESS` y `RUTA_CSV` dentro del script. La extracción puede tardar según la cantidad de audios.

### 3. Generar los otros vectores

```bash
python Vectores.py
```

[Vectores.py](Vectores.py) lee el CSV original y genera:

- `caracteristicas_ravdess_mfcc.csv`: MFCC y las características compartidas distintas de LPC.
- `caracteristicas_ravdess_lpc.csv`: LPC y las características compartidas distintas de MFCC.

Ambos conservan las columnas de identificación y emoción. `caracteristicas_ravdess.csv` permanece como el conjunto completo.

### 4. Entrenar y evaluar modelos

```bash
python mlp.py
python cnn.py
python knn.py
python gmm.py
```

Puedes ejecutar cada modelo por separado una vez generado el CSV que hayas seleccionado:

- [mlp.py](mlp.py): red neuronal multicapa con salida softmax. También contiene funciones compartidas de carga, separación y evaluación.
- [cnn.py](cnn.py): red convolucional 1D aplicada al vector de características; reutiliza las funciones de la MLP.
- [knn.py](knn.py): clasificador no paramétrico de vecinos más cercanos. `K` permite cambiar el número de vecinos; actualmente es 5.
- [gmm.py](gmm.py): clasificador paramétrico que ajusta una mezcla gaussiana por emoción y usa las proporciones de clase aprendidas. `n_components` y `covariance_type` permiten configurar las mezclas; actualmente son 2 y `diag`.
- [modelos_clasicos.py](modelos_clasicos.py): pipeline compartido por KNN y GMM. Se importa desde esos scripts y no es necesario ejecutarlo directamente.

Los cuatro modelos separan entrenamiento, validación y prueba por actriz, usando la misma función y semilla de división. El escalador se ajusta únicamente con entrenamiento. La MLP y la CNN usan validación para la parada temprana; KNN y GMM informan su exactitud en validación. En prueba se muestran la exactitud, la matriz de confusión y el reporte de precisión, recall y F1 por clase.

Para comparar modelos, utiliza el mismo CSV y conserva la prueba para la evaluación final. La división por actriz es reproducible, pero el entrenamiento de las redes puede variar entre ejecuciones.

## Seleccionar el CSV

Las rutas están definidas en [mlp.py](mlp.py):

| Constante | Archivo | Etiqueta en el nombre |
|---|---|---|
| `RUTA_CSV_OG` | `caracteristicas_ravdess.csv` | `ALL` |
| `RUTA_CSV_MFCC` | `caracteristicas_ravdess_mfcc.csv` | `MFCC` |
| `RUTA_CSV_LPC` | `caracteristicas_ravdess_lpc.csv` | `LPC` |

En [mlp.py](mlp.py) y [cnn.py](cnn.py), cambia la variable `ruta` al inicio de `main()`:

```python
ruta = RUTA_CSV_MFCC
```

En [knn.py](knn.py) y [gmm.py](gmm.py), cambia la constante `RUTA_CSV`:

```python
RUTA_CSV = RUTA_CSV_MFCC
```

También puedes elegir `RUTA_CSV_OG` o `RUTA_CSV_LPC`. Actualmente los cuatro scripts seleccionan LPC. Guarda el cambio y ejecuta el script normalmente; no se requiere un argumento de línea de comandos.

## Nomenclatura y archivos guardados

Los resultados de cada ejecución se guardan en:

```text
models/<MODELO>_<VECTOR>_<AAAAMMDD>/
```

`MODELO` es `MLP`, `CNN`, `KNN` o `GMM`; `VECTOR` es `ALL`, `MFCC` o `LPC`; y `AAAAMMDD` es la fecha local. Por ejemplo:

```text
models/MLP_LPC_20261128/
├── MLP_LPC_20261128.keras
├── MLP_LPC_20261128.h5
├── MLP_LPC_20261128_escalador.pkl
├── MLP_LPC_20261128_metadatos.json
├── MLP_LPC_20261128_matriz_confusion.png
└── MLP_LPC_20261128_salida.txt
```

MLP y CNN guardan la red en `.keras` y `.h5`; KNN y GMM guardan el modelo en `.pkl` en lugar de esos dos archivos. Todos guardan el escalador, el orden de características y clases en los metadatos, la figura y la salida de consola. La figura usa **filas para la emoción real** y **columnas para la predicción**.

El aviso de Keras al guardar `.h5` indica que es un formato heredado; también se guarda la versión nativa `.keras`. Para predecir con un modelo guardado, extrae las mismas características, ordénalas según los metadatos y aplica el escalador guardado; la CNN también necesita añadir la dimensión de canal. Carga archivos `.pkl` solo de fuentes confiables.

**Las ejecuciones del mismo modelo y vector en el mismo día usan el mismo nombre y sobrescriben los archivos existentes.** Guarda una copia si deseas conservar experimentos anteriores.

## Datos y Git

El archivo `.gitignore` excluye ZIP, cachés de Python y la configuración de VS Code; no excluye automáticamente los CSV, audios, modelos ni resultados generados. Revisa lo que vas a subir y las condiciones de uso del corpus antes de incluir datos o artefactos en GitHub.
