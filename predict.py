from pathlib import Path
import joblib
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "spam_classifier.pkl"
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. Run: python train_model.py"
        )
    return joblib.load(MODEL_PATH)
def predict_message(message, model=None):
    if not isinstance(message, str) or not message.strip():
        raise ValueError("Please enter a non-empty message.")
    if model is None:
        model = load_model()
    prediction = model.predict([message.strip()])[0]
    probabilities = model.predict_proba([message.strip()])[0]
    classes = list(model.classes_)
    confidence = float(probabilities[classes.index(prediction)])
    return prediction, confidence