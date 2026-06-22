# utils/preprocess.py

# -----------------------------------------------------------------------------
# Change the preprocess functions as needed 
# -----------------------------------------------------------------------------
import cv2
import numpy as np

def preprocess_image(image_path, input_details):
    # Extraer shape y dtype desde el modelo
    input_shape = input_details['shape']
    input_dtype = input_details['dtype']

    # Leer imagen
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Failed to load image at {image_path}")

    # Convertir BGR → RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Resize
    img = cv2.resize(img, (input_shape[2], input_shape[1]))

    # Convertir tipo
    img = img.astype(input_dtype)

    # Agregar batch
    img = np.expand_dims(img, axis=0)

    return img