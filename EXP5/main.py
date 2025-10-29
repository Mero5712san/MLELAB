import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing import image
import numpy as np
import os
import random

base_path = r"C:\Users\Merosan\Downloads\mrsn\Dataset"
train_dir = os.path.join(base_path, "Train")
val_dir   = os.path.join(base_path, "Val")
predict_dir = os.path.join(base_path, "Prediction")

print("Train folder exists:", os.path.exists(train_dir))
print("Val folder exists:", os.path.exists(val_dir))
print("Prediction folder exists:", os.path.exists(predict_dir))

img_size = 150
batch_size = 32

train_datagen = ImageDataGenerator(rescale=1./255, 
                                   rotation_range=20,
                                   zoom_range=0.2,
                                   horizontal_flip=True)

val_datagen = ImageDataGenerator(rescale=1./255)

train_data = train_datagen.flow_from_directory(
    train_dir,
    target_size=(img_size, img_size),
    batch_size=batch_size,
    class_mode='binary'
)

val_data = val_datagen.flow_from_directory(
    val_dir,
    target_size=(img_size, img_size),
    batch_size=batch_size,
    class_mode='binary'
)

model = Sequential([
    Input(shape=(img_size, img_size, 3)),
    Conv2D(32, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer=Adam(learning_rate=0.001),
              loss='binary_crossentropy',
              metrics=['accuracy'])

print(" Training started...")
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=5 
)
print(" Training complete.")

raw_labels = list(train_data.class_indices.keys()) 
class_labels = ["Pneumonia" if lbl.lower() == "covid" else lbl for lbl in raw_labels]
print("Class labels used:", class_labels)

print(" Starting single image prediction...")

img_name = random.choice(os.listdir(predict_dir)) 
img_path = os.path.join(predict_dir, img_name)

img = image.load_img(img_path, target_size=(img_size, img_size))
img_array = image.img_to_array(img) / 255.0
img_array = np.expand_dims(img_array, axis=0)

prediction = model.predict(img_array, verbose=0)
predicted_class = class_labels[int(prediction[0][0] > 0.5)]

print(f"Random test image: {img_name} → {predicted_class}")
print(" Prediction complete.")
