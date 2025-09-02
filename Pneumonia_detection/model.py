import tensorflow as tf
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image


model = load_model("chest_xray.h5")


def preprocess_image(img_path):
    img = image.load_img(img_path, target_size=(224, 224)) 
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)  
    img_array /= 255.0  
    return img_array


def predict_pneumonia(img_path):
    processed_img = preprocess_image(img_path)
    prediction = model.predict(processed_img)
    # return "Pneumonia" if prediction[0][0] > 0.5 else "Normal"
    result = "Pneumonia" if np.argmax(prediction) == 1 else "Normal"
    return result

