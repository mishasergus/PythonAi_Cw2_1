import numpy as np
import tf_keras
from PIL import Image
import cv2
import time


# model = tf_keras.models.load_model(
#     "model/keras_model.h5",
#     compile=False)
#
# with open("model/labels.txt")as file:
#     class_names= [
#         line.strip().split(" ",1)[-1]
#         for line in file
#     ]
#
# image = Image.open("test_images/dsm-fruit-nutrition-facts-1.jpg").convert("RGB")
# image = image.resize((224,224))
#
# image_array = np.asarray(image,dtype=np.float32)
#
# image_array = (image_array/127.5) - 1
#
# image_array = np.expand_dims(image_array, axis=0)
#
#
# predictions = model.predict(image_array)
# index = np.argmax(predictions[0])
#
# print(predictions)
# print("Об'єкт", class_names[index])
# print("Впевненість ", predictions[0][index] * 100, " %")
#
# images = [
#     Image.open("test_images/dsm-fruit-nutrition-facts-1.jpg").convert("RGB").resize((224,224)),
#     Image.open("test_images/images.jpg").convert("RGB").resize((224,224))
# ]


cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Не вдалося відкрити камеру")

model = tf_keras.models.load_model(
    "model/m2/keras_model.h5",
    compile=False)

with open("model/m2/labels.txt")as file:
    class_names= [
        line.strip().split(" ",1)[-1]
        for line in file
    ]

INTERVAL = 1.0
last_predict_time = 0.0

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        now = time.monotonic()
        if now - last_predict_time >= INTERVAL:
            last_predict_time = now
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_LINEAR)
            image_array = (resized.astype(np.float32) / 127.5) - 1.0
            image_array = np.expand_dims(image_array, axis=0)

            predictions = model.predict(image_array)
            index = np.argmax(predictions[0])

            print(predictions)
            print("Об'єкт", class_names[index])
            print("Впевненість ", predictions[0][index] * 100, " %")
finally:
    cap.release()
