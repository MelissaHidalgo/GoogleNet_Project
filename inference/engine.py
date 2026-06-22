# inference/engine.py
import time

class InferenceEngine:
    def __init__(self, model, preprocess, postprocess):
        self.model = model
        self.preprocess = preprocess
        self.postprocess = postprocess

    def run(self, image_path):
        input_data = self.preprocess(image_path, self.model.input_details[0])

        start = time.time()
        output = self.model.predict(input_data)
        end = time.time()

        results = self.postprocess(output)

        return results, end - start