# USAMOS KERAS PARA CONSTRUIR REDES NEURONALES CONVOLUCIONALES (CNN)
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense

# DEFINIMOS LA ARQUITECTURA DE LA CNN
# LE PODEMOS METER MÁS CAPAS CONVOLUCIONALES Y DE POOLING SI QUEREMOS :)
cnn = Sequential()

# CAPA CONVOLUCIONAL
# ESTA CAPA DETECTA CARACTERÍSTICAS LOCALES DE LA IMAGEN COMO BORDES, TEXTURAS, ETC.
cnn.add(Conv2D(32, (3, 3), activation='relu', input_shape=(64, 64, 3)))
# La función de activación puede ser:
# 'relu' es comúnmente usada en capas convolucionales
# 'sigmoid' o 'softmax' se usan en la capa de salida dependiendo del problema

# CAPA DE MAX POOLING
# AÑADIMOS LA CAPA DE MAX POOLING DESPUÉS DE LA PRIMERA CAPA CONVOLUCIONAL
# esta capa reduce la dimensionalidad de la salida de la capa convolucional anterior
cnn.add(MaxPooling2D(pool_size=(2, 2)))

# OTRA CAPA CONVOLUCIONAL (OPCIONAL)
# ESTA CAPA DETECTA CARACTERÍSTICAS MÁS COMPLEJAS DE LA IMAGEN COMO FORMAS Y PATRONES
cnn.add(Conv2D(64, (3, 3), activation='relu'))
cnn.add(MaxPooling2D(pool_size=(2, 2)))

# OTRA CAPA CONVOLUCIONAL (OPCIONAL)
# ESTA CAPA DETECTA CARACTERÍSTICAS AÚN MÁS COMPLEJAS DE LA IMAGEN
cnn.add(Conv2D(128, (3, 3), activation='relu'))
cnn.add(MaxPooling2D(pool_size=(2, 2)))


# APLANAMOS LA SALIDA
# APLANAMOS LA SALIDA DE LAS CAPAS CONVOLUCIONALES Y DE POOLING
# ESTO CONVIERTE LA MATRIZ 2D EN UN VECTOR 1D PARA QUE PUEDA SER USADO POR LA CAPA COMPLETAMENTE CONECTADA
cnn.add(Flatten())
# CAPA COMPLETAMENTE CONECTADA
# ESTA CAPA COMBINA TODAS LAS CARACTERÍSTICAS DETECTADAS POR LAS CAPAS ANTERIORES
# Y PERMITE QUE LA RED APRENDA RELACIONES MÁS COMPLEJAS ENTRE ELLAS
cnn.add(Dense(units=128, activation='relu'))
cnn.add(Dense(units=1, activation='sigmoid'))

# COMPILAMOS EL MODELO
# LA FUNCIÓN DE PÉRDIDA 'binary_crossentropy' SE USA PARA PROBLEMAS DE CLASIFICACIÓN BINARIA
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

cnn.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# MOSTRAMOS EL RESUMEN DEL MODELO
cnn.summary()

# ENTRENAMOS EL MODELO.  <---- el diablo, AQUÍ LE METEMOS LOS DATOS
# cnn.fit(x_train, y_train, epochs=10, batch_size=32, validation_data=(x_val, y_val))
