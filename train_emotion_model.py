# train_emotion_model.py
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint
from sklearn.utils.class_weight import compute_class_weight

# --- Paths ---
train_dir = "data/train"  # replace with your training folder
val_dir = "data/test"     # replace with your validation folder

# --- Parameters ---
img_size = (48, 48)
batch_size = 64
epochs = 50

# --- Data Augmentation ---
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True
)

val_datagen = ImageDataGenerator(rescale=1./255)

# --- Data Generators ---
train_gen = train_datagen.flow_from_directory(
    train_dir, target_size=img_size, color_mode="grayscale",
    batch_size=batch_size, class_mode="categorical"
)

val_gen = val_datagen.flow_from_directory(
    val_dir, target_size=img_size, color_mode="grayscale",
    batch_size=batch_size, class_mode="categorical"
)

# --- Model Architecture (VGG-style CNN) ---
model = Sequential([
    Conv2D(64, (3,3), activation="relu", input_shape=(48,48,1)),
    BatchNormalization(),
    MaxPooling2D(2,2),

    Conv2D(128, (3,3), activation="relu"),
    BatchNormalization(),
    MaxPooling2D(2,2),

    Conv2D(256, (3,3), activation="relu"),
    BatchNormalization(),
    MaxPooling2D(2,2),

    Flatten(),
    Dense(256, activation="relu"),
    Dropout(0.5),
    Dense(7, activation="softmax")  # 7 emotions
])

model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
model.summary()

# --- Compute class weights ---
class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(train_gen.classes),
    y=train_gen.classes
)
class_weights = dict(enumerate(class_weights))
print("Class Weights:", class_weights)

# --- Save best model during training ---
checkpoint = ModelCheckpoint("emotion_model.h5", save_best_only=True, monitor="val_accuracy", mode="max")

# --- Train the model ---
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=epochs,
    class_weight=class_weights,
    callbacks=[checkpoint]
)

# --- Save final model ---
model.save("emotion_model.h5")
print("Training complete. Model saved as 'emotion_model.h5'")
