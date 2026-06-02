# inference/model.py
import ai_edge_litert.interpreter as tflite

class TFLiteModel:
    def __init__(self, model_path, delegate=None):
        """
        Initialize a TensorFlow Lite model for inference.
        Args:
            model_path (str): Path to the .tflite model file.
            delegate (optional): Hardware delegate (e.g., GPU, DSP, NPU) for acceleration.
        """
        if delegate:
            self.model = tflite.Interpreter(
                model_path=model_path,
                experimental_delegates=[delegate]
            )
        else:
            self.model = tflite.Interpreter(model_path=model_path)

        self.model.allocate_tensors()
        self.input_details = self.model.get_input_details()
        self.output_details = self.model.get_output_details()

    def predict(self, input_data):
        """
        Run inference on the provided input data.
        Args:
            input_data (np.ndarray): Preprocessed input matching model requirements.
        Returns:
            np.ndarray: Raw model output tensor.
        """
        self.model.set_tensor(self.input_details[0]['index'], input_data)
        self.model.invoke()
        return self.model.get_tensor(self.output_details[0]['index'])