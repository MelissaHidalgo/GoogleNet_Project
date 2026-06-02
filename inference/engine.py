# inference/engine.py
import time

class InferenceEngine:
    def __init__(self, model, preprocess, postprocess):
        """
        Initialize the inference engine.
        Args:
            model: Model object that exposes `predict()` and `input_details`.
            preprocess: Function to transform raw input data into model-ready format.
            postprocess: Function to transform raw model output into usable results.
        """
        self.model = model
        self.preprocess = preprocess
        self.postprocess = postprocess

    def run(self, input_data):
        """
        Run inference on the given input data.
        Steps:
        1. Preprocess input data based on model requirements.
        2. Run model prediction and measure inference time.
        3. Postprocess raw output into final results.
        Args:
            input_data: Raw input data (e.g., image, audio, sensor data).
        Returns:
            tuple: (results, inference_time_seconds)
        """
        input_data = self.preprocess(input_data, self.model.input_details[0])

        start = time.time()
        output = self.model.predict(input_data)
        end = time.time()

        results = self.postprocess(output)

        return results, end - start