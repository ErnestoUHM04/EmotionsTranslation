# USAMOS KERAS PARA CONSTRUIR REDES NEURONALES CONVOLUCIONALES (CNN)
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense

# DEFINIMOS LA ARQUITECTURA DE LA CNN
# LE PODEMOS METER MÁS CAPAS CONVOLUCIONALES Y DE POOLING SI QUEREMOS :)
cnn = Sequential()

# CAPA CONVOLUCIONAL
cnn.add(Conv2D(32, (3, 3), activation='relu', input_shape=(64, 64, 3)))
# La función de activación puede ser:
# 'relu' es comúnmente usada en capas convolucionales
# 'sigmoid' o 'softmax' se usan en la capa de salida dependiendo del problema

# CAPA DE MAX POOLING
cnn.add(MaxPooling2D(pool_size=(2, 2)))

# OTRA CAPA CONVOLUCIONAL (OPCIONAL)
cnn.add(Conv2D(64, (3, 3), activation='relu'))
cnn.add(MaxPooling2D(pool_size=(2, 2)))

# OTRA CAPA CONVOLUCIONAL (OPCIONAL)
cnn.add(Conv2D(128, (3, 3), activation='relu'))
cnn.add(MaxPooling2D(pool_size=(2, 2)))


# APLANAMOS LA SALIDA
cnn.add(Flatten())
# CAPA COMPLETAMENTE CONECTADA
cnn.add(Dense(units=128, activation='relu'))
cnn.add(Dense(units=1, activation='sigmoid'))

# COMPILAMOS EL MODELO
cnn.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# MOSTRAMOS EL RESUMEN DEL MODELO
cnn.summary()

# ENTRENAMOS EL MODELO.  <---- el diablo, AQUÍ LE METEMOS LOS DATOS
# cnn.fit(x_train, y_train, epochs=10, batch_size=32, validation_data=(x_val, y_val))
