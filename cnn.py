# USAMOS KERAS PARA CONSTRUIR REDES NEURONALES CONVOLUCIONALES (CNN)
from keras.models import Sequential
from keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Input
from keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from mlp import CLASES, cargar_datos

import tensorflow as tf

gpus = tf.config.list_physical_devices("GPU")
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

def crear_modelo(numero_caracteristicas):
    """Construye y compila una CNN 1D para los vectores de características de audio."""
    # Las tres capas de pooling reducen la longitud a la mitad cada vez.
    if numero_caracteristicas < 8:
        raise ValueError("La CNN requiere al menos 8 características por audio.")

    # DEFINIMOS LA ARQUITECTURA DE LA CNN
    # LE PODEMOS METER MÁS CAPAS CONVOLUCIONALES Y DE POOLING SI QUEREMOS :)
    cnn = Sequential()

    # CAPA CONVOLUCIONAL
    # Los 32 filtros recorren grupos de 3 valores del vector de características.
    # padding='same' conserva su longitud; cada audio tiene un canal.
    # El orden de las columnas afecta las vecindades que ve la convolución.
    cnn.add(Input(shape=(numero_caracteristicas, 1)))
    cnn.add(Conv1D(32, 3, padding='same', activation='relu'))
    # La función de activación puede ser:
    # 'relu' es comúnmente usada en capas convolucionales
    # 'sigmoid' o 'softmax' se usan en la capa de salida dependiendo del problema

    # CAPA DE MAX POOLING
    # AÑADIMOS LA CAPA DE MAX POOLING DESPUÉS DE LA PRIMERA CAPA CONVOLUCIONAL
    # esta capa reduce la dimensionalidad de la salida de la capa convolucional anterior
    cnn.add(MaxPooling1D(pool_size=2))

    # OTRA CAPA CONVOLUCIONAL (OPCIONAL)
    # Aprende combinaciones de los patrones detectados en el vector anterior.
    cnn.add(Conv1D(64, 3, padding='same', activation='relu'))
    cnn.add(MaxPooling1D(pool_size=2))

    # OTRA CAPA CONVOLUCIONAL (OPCIONAL)
    # Una tercera capa puede aprender combinaciones de patrones más complejas.
    cnn.add(Conv1D(128, 3, padding='same', activation='relu'))
    cnn.add(MaxPooling1D(pool_size=2))

    # APLANAMOS LA SALIDA
    # APLANAMOS LA SALIDA DE LAS CAPAS CONVOLUCIONALES Y DE POOLING
    # ESTO CONVIERTE LA SALIDA EN UN VECTOR 1D PARA LA CAPA COMPLETAMENTE CONECTADA
    cnn.add(Flatten())
    # CAPA COMPLETAMENTE CONECTADA
    # ESTA CAPA COMBINA TODAS LAS CARACTERÍSTICAS DETECTADAS POR LAS CAPAS ANTERIORES
    # Y PERMITE QUE LA RED APRENDA RELACIONES MÁS COMPLEJAS ENTRE ELLAS
    cnn.add(Dense(units=128, activation='relu'))
    # Una salida por emoción; softmax produce probabilidades que suman 1.
    cnn.add(Dense(units=len(CLASES), activation='softmax'))

    # COMPILAMOS EL MODELO
    # LA FUNCIÓN DE PÉRDIDA 'binary_crossentropy' SE USA PARA PROBLEMAS DE CLASIFICACIÓN BINARIA
    # Aquí usamos sparse_categorical_crossentropy para varias clases con etiquetas enteras.
    # EL OPTIMIZADOR puede ser:
    # 'adam' es eficiente y generalmente funciona bien
    # 'sgd' es el descenso de gradiente estocástico clásico
    # 'rmsprop' es útil para problemas con gradientes ruidosos o no estacionarios
    # 'adagrad' es útil para problemas con características dispersas
    # 'adadelta' es una extensión de 'adagrad' que busca mejorar su rendimiento en problemas con gradientes escasos

    # la perdida puede ser:
    # 'binary_crossentropy' para clasificación binaria
    # 'categorical_crossentropy' para clasificación multiclase
    # 'mean_squared_error' para regresión

    # la métrica puede ser:
    # 'accuracy' para precisión
    # 'precision' para precisión positiva
    # 'recall' para sensibilidad
    # 'f1_score' para la medida F1

    cnn.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

    return cnn


def main():
    """Carga las características, entrena la CNN y evalúa los audios de prueba."""
    # Se utiliza la misma carga y codificación de emociones que en la MLP.
    x, y, columnas_caracteristicas = cargar_datos()

    # Reserva el 20% para prueba y conserva aproximadamente la proporción de clases.
    # random_state=42 hace reproducible esta división, no el entrenamiento completo.
    x_entrenamiento, x_prueba, y_entrenamiento, y_prueba = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # Ajusta la escala con entrenamiento y aplica la misma transformación a prueba.
    escalador = StandardScaler()
    x_entrenamiento = escalador.fit_transform(x_entrenamiento)
    x_prueba = escalador.transform(x_prueba)

    # Conv1D espera (audios, características, canales), con un canal por vector.
    # Estas posiciones son características agregadas, no instantes de tiempo:
    # la CNN explora relaciones entre columnas vecinas en el orden del CSV.
    x_entrenamiento = x_entrenamiento[..., None]
    x_prueba = x_prueba[..., None]

    cnn = crear_modelo(len(columnas_caracteristicas))

    # MOSTRAMOS EL RESUMEN DEL MODELO
    cnn.summary()

    # ENTRENAMOS EL MODELO.  <---- el diablo, AQUÍ LE METEMOS LOS DATOS
    # Detiene el entrenamiento tras 8 épocas sin mejora de la pérdida de validación.
    # Recupera los pesos de la época con la menor pérdida de validación.
    parada_temprana = EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True,
    )

    # epochs limita los recorridos; batch_size controla las muestras por actualización.
    # validation_split reserva el 20% de entrenamiento para validar en cada época.
    cnn.fit(
        x_entrenamiento,
        y_entrenamiento,
        epochs=50,
        batch_size=32,
        validation_split=0.2,
        callbacks=[parada_temprana],
        verbose=1,
    )

    # cnn.fit(x_train, y_train, epochs=10, batch_size=32, validation_data=(x_val, y_val))

    # La prueba no participa en el ajuste de pesos ni en la parada temprana.
    perdida, exactitud = cnn.evaluate(x_prueba, y_prueba, verbose=0)
    print(f"\nPérdida en prueba: {perdida:.4f}")
    print(f"Exactitud en prueba: {exactitud:.4f}")


if __name__ == "__main__":
    main()
