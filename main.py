# -----------------------------------------------------------------------------
# Simple CLI Main for Image Classification
# -----------------------------------------------------------------------------

import sys
import ai_edge_litert.interpreter as tflite

# Importar módulos
from inference.model import TFLiteModel
from inference.engine import InferenceEngine
from utils.preprocess import preprocess_image
from utils.postprocess import classify
from utils.labels import load_labels

# ========= Constants =========
TF_MODEL = "googlenet_quantized.tflite"
LABELS = "imagenet_labels.txt"
DELEGATE_PATH = "libQnnTFLiteDelegate.so"

# ========= Engine Factory =========
def create_engine(use_delegate=False):
    
    labels = load_labels(LABELS) # Load labels once 

    if use_delegate:
        try:
            delegate_options = {'backend_type': 'htp'}   # Hexagon Tensor Processor (DSP Qualcomm)
            delegate = tflite.load_delegate(DELEGATE_PATH, delegate_options)
            print("INFO: Using QNN delegate (HTP)")
            model = TFLiteModel(TF_MODEL, delegate)
        except Exception as e:
            print(f"WARNING: Delegate failed: {e}")
            print("INFO: Falling back to CPU")
            model = TFLiteModel(TF_MODEL)
    else:
        model = TFLiteModel(TF_MODEL)

    return InferenceEngine(
        model,
        preprocess_image,
        lambda output: classify(output, labels) # postprocess función diferida: se ejecuta después de la inferencia
    )


# ========= Main =========
def main():
    if len(sys.argv) < 2:
        print("Usage: python main.py <image_path> <--delegate>")
        sys.exit(1)

    image_path = sys.argv[1]                  # Image Path is second argument
    use_delegate = "--delegate" in sys.argv   
    print(f"\nImage: {image_path}")
    print(f"Delegate enabled: {use_delegate}\n")

    engine = create_engine(use_delegate)
    results, inference_time = engine.run(image_path)

    print("Top Predictions:")
    print("----------------------------")
    for label, prob in results:
        print(f"{label:<20} {prob:.2f}%")
    print("----------------------------")
    print(f"Inference time: {inference_time:.4f} seconds\n")

if __name__ == "__main__":
     main()