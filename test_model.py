import joblib
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "deployment_bundle.pkl"

# Load existing trained model
bundle = joblib.load(MODEL_PATH)

model = bundle["model"]
encoder = bundle["label_encoder"]

print("Model loaded successfully!")
print("Model type:", bundle["model_type"])
print("Expected features:", bundle["n_input_features_expected"])
print("Classes:", encoder.classes_)
print("Confidence threshold:", bundle["confidence_threshold"])

# Test whether the model accepts 142 features
sample = np.zeros((1, 142))

prediction = model.predict(sample)
alphabet = encoder.inverse_transform(prediction)[0]

print("Input shape:", sample.shape)
print("Test prediction:", alphabet)
print("Model verification successful!")