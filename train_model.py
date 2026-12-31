from pathlib import Path
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "spam.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "spam_classifier.pkl"
def main():
     data = pd.read_csv(
        DATA_PATH,
        sep="\t",
        header=None,
        names=["label", "message"],
        encoding="utf-8"
     )
     data = data.dropna(subset=["label", "message"])
     data["label"] = data["label"].astype(str).str.strip().str.lower()
     data["message"] = data["message"].astype(str).str.strip()
     data = data[data["label"].isin(["ham", "spam"])]
     data = data[data["message"] != ""]
     data = data.drop_duplicates(subset=["label", "message"])
     print("Dataset rows after cleaning:", len(data))
     print("\nLabel counts:")
     print(data["label"].value_counts())
     # Split before fitting the vectorizer to avoid data leakage.
     X_train, X_test, y_train, y_test = train_test_split(
        data["message"],
        data["label"],
        test_size=0.20,
        random_state=42,
        stratify=data["label"]
     )
     # One pipeline keeps vectorization and classification together.
     model = Pipeline([
         ("tfidf", TfidfVectorizer(
            lowercase=True,
            stop_words="english"
        )),
        ("classifier", MultinomialNB())
     ])
     model.fit(X_train, y_train)
     predictions = model.predict(X_test)
     print("\nAccuracy:", round(accuracy_score(y_test, predictions), 4))
     print("\nClassification report:")
     print(classification_report(y_test, predictions, zero_division=0))
     print("Confusion matrix [ham, spam]:")
     print(confusion_matrix(y_test, predictions, labels=["ham", "spam"]))
     MODEL_DIR.mkdir(parents=True, exist_ok=True)
     joblib.dump(model, MODEL_PATH)
     print("\nModel saved to:", MODEL_PATH)
if __name__ == "__main__":
        main()