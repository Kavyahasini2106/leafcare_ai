
import os
import json
import numpy as np
import tensorflow as tf
from PIL import Image
from mesa import Agent, Model

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "leaf_disease_model.keras")
CLASS_PATH = os.path.join(BASE_DIR, "class_names.json")

cnn_model = tf.keras.models.load_model(MODEL_PATH)

with open(CLASS_PATH, "r") as f:
    class_names = json.load(f)


class PlantContext:
    def __init__(self, image, crop, soil):
        self.image = image
        self.crop = crop
        self.soil = soil
        self.disease = None
        self.confidence = None
        self.top_predictions = []
        self.diagnosis = None
        self.severity = None
        self.fertilizer = None
        self.report = {}


class InputAgent(Agent):
    def __init__(self, model, context):
        super().__init__(model)
        self.context = context

    def step(self):
        if self.context.image is None:
            raise ValueError("Please upload a leaf image.")
        self.context.image = (
            self.context.image.convert("RGB").resize((160, 160))
        )


class DiseaseDetectionAgent(Agent):
    def __init__(self, model, context):
        super().__init__(model)
        self.context = context

    def step(self):
        arr = np.array(self.context.image, dtype=np.float32)
        arr = np.expand_dims(arr, axis=0)

        predictions = cnn_model.predict(arr, verbose=0)[0]
        indices = np.argsort(predictions)[-3:][::-1]

        self.context.top_predictions = [
            {
                "disease": class_names[i],
                "confidence": round(float(predictions[i] * 100), 2)
            }
            for i in indices
        ]

        best = indices[0]
        self.context.disease = class_names[best]
        self.context.confidence = float(predictions[best] * 100)


class DiagnosisAgent(Agent):
    def __init__(self, model, context):
        super().__init__(model)
        self.context = context

    def step(self):
        disease = self.context.disease.lower()
        confidence = self.context.confidence

        if "healthy" in disease:
            self.context.severity = "Healthy"
            self.context.diagnosis = "No disease detected by the model."
        elif confidence < 55:
            self.context.severity = "Uncertain"
            self.context.diagnosis = "Prediction needs further inspection."
        elif confidence < 80:
            self.context.severity = "Moderate screening concern"
            self.context.diagnosis = "Inspect the plant and monitor symptoms."
        else:
            self.context.severity = "High-confidence prediction"
            self.context.diagnosis = "Model predicts this disease with high confidence."

class FertilizerAgent(Agent):
    def __init__(self, model, context):
        super().__init__(model)
        self.context = context

    def step(self):
        disease = self.context.disease.lower()

        if "healthy" in disease:
            recommendation = (
                "Maintain balanced crop nutrition using soil-test-based "
                "NPK fertilizer. Continue regular monitoring."
            )
        elif any(word in disease for word in
                 ["blight", "spot", "rot", "rust", "mildew"]):
            recommendation = (
                "Avoid excessive nitrogen. Maintain balanced nutrition "
                "based on soil testing and follow appropriate disease "
                "management practices."
            )
        else:
            recommendation = (
                "Use balanced crop nutrition guided by soil testing "
                "and crop-specific agricultural recommendations."
            )

        self.context.fertilizer = recommendation


class CoordinatorAgent(Agent):
    def __init__(self, model, context):
        super().__init__(model)
        self.context = context

    def step(self):
        self.context.report = {
            "Crop": self.context.crop,
            "Disease": self.context.disease,
            "Confidence": f"{self.context.confidence:.2f}%",
            "Top 3 Predictions": self.context.top_predictions,
            "Screening Assessment": self.context.severity,
            "Diagnosis": self.context.diagnosis,
            "Fertilizer Recommendation": self.context.fertilizer,
            "Soil Type": self.context.soil
        }


class PlantDiseaseModel(Model):
    def __init__(self, image, crop, soil):
        super().__init__()
        self.context = PlantContext(image, crop, soil)

        self.input_agent = InputAgent(self, self.context)
        self.detection_agent = DiseaseDetectionAgent(self, self.context)
        self.diagnosis_agent = DiagnosisAgent(self, self.context)
        self.fertilizer_agent = FertilizerAgent(self, self.context)
        self.coordinator_agent = CoordinatorAgent(self, self.context)

    def run_analysis(self):
        self.agents.do("step")
        return self.context.report
