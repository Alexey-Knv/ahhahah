import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
import os

print("=" * 50)
print("♻️  ОБУЧЕНИЕ МОДЕЛИ СОРТИРОВКИ МУСОРА")
print("=" * 50)
print(f"TensorFlow версия: {tf.__version__}")

DATA_DIR = "Garbage"
IMG_SIZE = (224, 224)
BATCH = 32

if not os.path.exists(DATA_DIR):
    print(f"\n❌ Ошибка: Папка '{DATA_DIR}' не найдена!")
    print("Создайте папку с изображениями мусора (подпапки = классы)")
    exit(1)

print("\n📂 Загрузка изображений...")
train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=IMG_SIZE,
    batch_size=BATCH,
)
val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=IMG_SIZE,
    batch_size=BATCH,
)

class_names = train_ds.class_names
num_classes = len(class_names)

print(f"\n📊 Статистика:")
print(f"   - Классов: {num_classes}")
print(f"   - Классы: {class_names}")

with open("class_names.txt", "w", encoding="utf-8") as f:
    for name in class_names:
        f.write(f"{name}\n")
print("\n✅ Названия классов сохранены в class_names.txt")

normalization = tf.keras.layers.Rescaling(1. / 255)
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.map(lambda x, y: (normalization(x), y)).prefetch(AUTOTUNE)
val_ds = val_ds.map(lambda x, y: (normalization(x), y)).prefetch(AUTOTUNE)

print("\n🏗️ Создание модели MobileNetV2...")
base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3),
)
base_model.trainable = False

inputs = tf.keras.Input(shape=(224, 224, 3))
x = base_model(inputs, training=False)
x = GlobalAveragePooling2D()(x)
outputs = Dense(num_classes, activation="softmax")(x)
model = Model(inputs, outputs)

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

print("\n📋 Структура модели:")
model.summary()

print("\n" + "=" * 50)
print("🚀 НАЧАЛО ОБУЧЕНИЯ МОДЕЛИ")
print("=" * 50)
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=5,
    verbose=1,
)

print("\n" + "=" * 50)
print("📊 РЕЗУЛЬТАТЫ ОБУЧЕНИЯ")
print("=" * 50)
print(f"✅ Точность на обучении: {history.history['accuracy'][-1]:.2%}")
print(f"✅ Точность на валидации: {history.history['val_accuracy'][-1]:.2%}")

print("\n💾 Сохранение модели...")
model.save("garbage_model.keras")
print("✅ Модель сохранена в garbage_model.keras")

print("\n" + "=" * 50)
print("🎉 ОБУЧЕНИЕ ЗАВЕРШЕНО УСПЕШНО!")
print("=" * 50)
print("\nТеперь можно запустить GUI приложение:")
print("   python gui.py")
