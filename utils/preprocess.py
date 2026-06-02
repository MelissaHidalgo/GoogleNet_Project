# utils/preprocess.py

# -----------------------------------------------------------------------------
# Change the preprocess functions as needed 
# -----------------------------------------------------------------------------
import cv2
import numpy as np

def preprocess_image(image_path, input_details):
    """
    Preprocess an image to match the model's input requirements.
    Steps:
    1. Load image from disk
    2. Convert color space (BGR -> RGB)
    3. Resize to model input size
    4. Convert data type
    5. Add batch dimension
    Args:
        image_path (str): Path to the image file.
        input_details (dict): Model input metadata (shape, dtype, etc.).
    Returns:
        np.ndarray: Preprocessed image ready for inference.
    """
    # Extract input shape and dtype from the model
    input_shape = input_details['shape']    # HWC (height, width, channels)
    input_dtype = input_details['dtype']

    # Debug: print model input details
    print(f"Input details: {input_details}")

    # Load image from file
    img = cv2.imread(image_path)   # HWC 
    if img is None:
        raise ValueError(f"Failed to load image at {image_path}")

    # BGR → RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Resize - Note: OpenCV uses (width, height)
    img = cv2.resize(img, (input_shape[2], input_shape[1]))

    # Convert image to required data type 
    img = img.astype(input_dtype)

    # Add batch BHWC
    img = np.expand_dims(img, axis=0)

    # Debug: print final shape
    print("Final shape:", img.shape)
    
    return img