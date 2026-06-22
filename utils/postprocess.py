# utils/postprocess.py

# -----------------------------------------------------------------------------
# Change the postprocess functions as needed 
# -----------------------------------------------------------------------------

import numpy as np

def softmax(logits):
    logits = logits.astype(np.float32)  # Convert logits to float32 for higher precision
    shifted_logits = logits - np.max(logits)             # Subtract the maximum logit to prevent overflow
    shifted_logits = np.clip(shifted_logits, -500, 500) # Clip the shifted logits to a safe range to prevent overflow in exp
    exp = np.exp(shifted_logits)        # Calculate the exponentials and normalize
    return exp / np.sum(exp)

def classify(output_data, labels, top_k=4):
    logits = output_data[0]
    probabilities = softmax(logits)

    indices = np.argsort(probabilities)[::-1][:top_k]
    return [(labels[i], probabilities[i] * 100) for i in indices]
