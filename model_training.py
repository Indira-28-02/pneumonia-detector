import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models

# Prepare data
train_gen = ImageDataGenerator(rescale=1./255)
train_data = train_gen.flow_from_directory(
    'chest_xray/train',
    target_size=(150, 150),
    class_mode='binary'
)
val_data = train_gen.flow_from_directory(
    'chest_xray/val',
    target_size=(150, 150),
    class_mode='binary'
)

# Build model
base = MobileNetV2(include_top=False, input_shape=(150, 150, 3), weights='imagenet')
base.trainable = False

model = models.Sequential([
    base,
    layers.GlobalAveragePooling2D(),
    layers.Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.fit(train_data, validation_data=val_data, epochs=5)

# Save model
model.save("pneumonia_model.h5")
