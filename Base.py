
import urllib.request
import zipfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import shutil
import sys
import traceback
import pandas as pd
import matplotlib.pyplot as plt
import librosa

CARPETA_SALIDA = Path(__file__).resolve().parent / "output_base"


class SalidaDuplicada:
    def __init__(self, consola, archivo):
        self.consola = consola
        self.archivo = archivo

    def write(self, texto):
        self.consola.write(texto)
        self.archivo.write(texto)
        self.flush()

    def flush(self):
        self.consola.flush()
        self.archivo.flush()


def guardar_y_mostrar_figura(nombre):
    plt.savefig(CARPETA_SALIDA / nombre, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close()


def descargar_ravdess():

    url = "https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip?download=1"

    # Ruta del archivo ZIP
    archivo_zip = Path("Audio_Speech_Actors_01-24.zip")

    # Descargar únicamente si no existe
    if not archivo_zip.exists():

        print("Descargando RAVDESS...")

        urllib.request.urlretrieve(url, archivo_zip)

        print("Descarga finalizada.")

    else:
        print("El archivo ZIP ya existe.")

    print("Archivo:", archivo_zip)

    # Verificar existencia y tamaño
    if not archivo_zip.exists():
        print("No se encontró el archivo ZIP.")
        return

    tamaño_mb = archivo_zip.stat().st_size / (1024 ** 2)

    print("Archivo encontrado correctamente.")
    print(f"Tamaño: {tamaño_mb:.2f} MB")

    # Verificar integridad del ZIP
    try:
        with zipfile.ZipFile(archivo_zip, "r") as zip_ref:

            archivos = zip_ref.namelist()

            print("Elementos en el ZIP:", len(archivos))

            archivo_dañado = zip_ref.testzip()

            if archivo_dañado is not None:
                print("Archivo dañado:", archivo_dañado)
                return

            print("Integridad verificada correctamente.")

            # Extraer corpus
            carpeta_extraccion = Path("RAVDESS")

            zip_ref.extractall(carpeta_extraccion)

            print("Corpus RAVDESS descomprimido correctamente.")
            print("Directorio:", carpeta_extraccion)

    except zipfile.BadZipFile:
        print("El archivo descargado no es un ZIP válido.")
        return


def filtrar_audios_femeninos():

    carpeta_actores = Path("RAVDESS/Audio_Speech_Actors_01-24")

    if not carpeta_actores.exists():
        print("No se encontró el directorio de actores.")
        return

    conservados = 0
    eliminados = 0
    total_audios = 0

    # Recorrer las carpetas de actores
    for carpeta in carpeta_actores.iterdir():

        if carpeta.is_dir() and carpeta.name.startswith("Actor_"):

            # Obtener identificador del actor
            actor = int(carpeta.name.split("_")[1])

            if actor % 2 == 0:

                # Conservar actores femeninos
                audios = list(carpeta.glob("*.wav"))

                conservados += 1
                total_audios += len(audios)

                print(f"Conservando {carpeta.name}: {len(audios)} audios")

            else:

                # Eliminar carpeta del actor masculino
                shutil.rmtree(carpeta)

                eliminados += 1

                print(f"Eliminando {carpeta.name}")

    print("\nFILTRADO FINALIZADO")
    print("-" * 45)
    print(f"Actores femeninos conservados: {conservados}")
    print(f"Actores masculinos eliminados: {eliminados}")
    print(f"Total de audios femeninos: {total_audios}")


def filtrar_emociones():

    carpeta_actores = Path("RAVDESS/Audio_Speech_Actors_01-24")

    emociones = {
        "01": "Neutral",
        "03": "Felicidad",
        "04": "Tristeza",
        "05": "Enojo"
    }

    conservados = 0
    eliminados = 0
    registros = []

    # Recorrer carpetas de las actrices
    for carpeta in sorted(carpeta_actores.iterdir()):

        if carpeta.is_dir() and carpeta.name.startswith("Actor_"):

            actor = int(carpeta.name.split("_")[1])

            # Recorrer archivos de audio
            for archivo in carpeta.glob("*.wav"):

                identificadores = archivo.stem.split("-")

                codigo_emocion = identificadores[2]

                if codigo_emocion in emociones:

                    emocion = emociones[codigo_emocion]

                    registros.append({
                        "Archivo": archivo.name,
                        "Ruta": str(archivo),
                        "Actor": actor,
                        "Codigo_Emocion": codigo_emocion,
                        "Emocion": emocion
                    })

                    conservados += 1

                else:

                    archivo.unlink()
                    eliminados += 1

    # Crear DataFrame
    df_ravdess = pd.DataFrame(registros)

    print("\nFILTRADO DE EMOCIONES FINALIZADO")
    print("-" * 45)
    print(f"Audios conservados: {conservados}")
    print(f"Audios eliminados: {eliminados}")

    print("\nDISTRIBUCIÓN POR EMOCIÓN")
    print("-" * 45)
    print(df_ravdess["Emocion"].value_counts())

    return df_ravdess

def visualizar_distribucion_emociones(df_ravdess):

    conteo_emociones = df_ravdess["Emocion"].value_counts()

    porcentajes = df_ravdess["Emocion"].value_counts(
        normalize=True
    ) * 100

    print("\nDISTRIBUCIÓN DE EMOCIONES")
    print("-" * 50)

    for emocion in conteo_emociones.index:

        cantidad = conteo_emociones[emocion]
        porcentaje = porcentajes[emocion]

        print(f"{emocion}: {cantidad} ({porcentaje:.2f}%)")

    # Crear gráfica
    plt.figure(figsize=(11, 6))

    barras = plt.bar(
        conteo_emociones.index,
        conteo_emociones.values,
        color="steelblue",
        edgecolor="black"
    )

    # Agregar cantidades encima de las barras
    for barra in barras:

        altura = barra.get_height()

        plt.text(
            barra.get_x() + barra.get_width() / 2,
            altura + 2,
            str(int(altura)),
            ha="center",
            fontsize=11
        )

    plt.title(
        "Distribución de emociones en RAVDESS",
        fontsize=15
    )

    plt.xlabel("Emoción", fontsize=12)
    plt.ylabel("Número de grabaciones", fontsize=12)

    plt.xticks(rotation=30)
    plt.ylim(0, max(conteo_emociones.values) * 1.15)

    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    guardar_y_mostrar_figura("distribucion_emociones.png")


def duracion_analisis(df_ravdess):

    print("ESTADÍSTICAS GENERALES DE DURACIÓN")
    print("-" * 50)

    print(df_ravdess["Duracion"].describe().round(3))

    print("\nDURACIÓN POR EMOCIÓN")
    print("-" * 50)

# Calculamos el promedio, la dispersión y los extremos de duración por emoción
    estadisticas_duracion = df_ravdess.groupby(
        "Emocion")["Duracion"].agg(
        ["mean", "std", "min", "max"])

    print(estadisticas_duracion.round(3))

    # Mostrar gráficas
    plt.figure(figsize = (10, 5))

# Agrupamos las duraciones en 30 intervalos para ver dónde se concentran
    plt.hist(
        df_ravdess["Duracion"],
        bins = 30,
        color = "steelblue",
        edgecolor = "black",
        alpha = 0.8)

# Marcamos la duración promedio en el histograma
    plt.axvline(
        df_ravdess["Duracion"].mean(),
        color = "blue",
        linestyle = "--",
        label = "Duración promedio")

    plt.title("Distribución de duración de las grabaciones")
    plt.xlabel("Duración (segundos)")
    plt.ylabel("Número de grabaciones")
    plt.legend()
    plt.grid(axis = "y", alpha = 0.3)
    plt.tight_layout()
    guardar_y_mostrar_figura("histograma_duracion.png")

    plt.figure(figsize = (9, 4))

    plt.boxplot(
        df_ravdess["Duracion"],
        orientation = "horizontal")

    plt.title("Diagrama de caja de duración")
    plt.xlabel("Duración (segundos)")
    plt.ylabel("Número de grabaciones")
    plt.grid(axis = "x", alpha = 0.3)
    plt.tight_layout()
    guardar_y_mostrar_figura("caja_duracion.png")

# Preparamos las duraciones de cada emoción para comparar sus cajas
    datos_duracion = []

    orden_emociones = ["Neutral", "Felicidad", "Tristeza", "Enojo"]

    for emocion in orden_emociones:

        duraciones = df_ravdess[
            df_ravdess["Emocion"] == emocion
        ]["Duracion"]

        datos_duracion.append(duraciones)

    plt.figure(figsize = (11, 6))

    plt.boxplot(
        datos_duracion,
        tick_labels = orden_emociones)

    plt.title("Distribución de duración por emoción")
    plt.xlabel("Emoción")
    plt.ylabel("Duración (segundos)")

    plt.xticks(rotation = 30)
    plt.grid(axis = "y", alpha = 0.3)
    plt.tight_layout()

    guardar_y_mostrar_figura("caja_duracion_por_emocion.png")

def main():

    descargar_ravdess()
    filtrar_audios_femeninos()
    df_ravdess = filtrar_emociones()

    # Agregar columna de duración
    df_ravdess["Duracion"] = df_ravdess["Ruta"].apply(
        lambda ruta: librosa.get_duration(path=ruta)
    )

    visualizar_distribucion_emociones(df_ravdess)
    duracion_analisis(df_ravdess)

if __name__ == "__main__":
    CARPETA_SALIDA.mkdir(parents=True, exist_ok=True)
    with (CARPETA_SALIDA / "salida.txt").open("w", encoding="utf-8") as archivo:
        with redirect_stdout(SalidaDuplicada(sys.stdout, archivo)), redirect_stderr(
            SalidaDuplicada(sys.stderr, archivo)
        ):
            try:
                main()
                print(f"\nResultados guardados en: {CARPETA_SALIDA}")
            except Exception:
                traceback.print_exc(file=archivo)
                raise