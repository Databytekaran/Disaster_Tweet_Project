"""Train the final model and save it to model/disaster_model.joblib.

Run once (and again whenever scikit-learn is upgraded):
    python train_model.py

Settings come from the notebooks:
    - Notebook 2: cleaning + 80:20 stratified split (random_state=42)
    - Notebook 3: TF-IDF unigrams (min_df=2, sublinear_tf=True, max_features=20000)
    - Notebook 4: Logistic Regression (C=1, class_weight="balanced"), tuned with 5-fold CV
"""
from pathlib import Path

import joblib
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline

from src.preprocessing import RANDOM_STATE, load_and_split

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "data" / "twitter_disaster.csv"
MODEL_PATH = BASE_DIR / "model" / "disaster_model.joblib"


def main():
    X_train, X_test, y_train, y_test = load_and_split(CSV_PATH)
    # Same split as the notebooks (5,404 train / 1,352 test)
    assert (len(X_train), len(X_test)) == (5404, 1352), "Split differs from the notebooks"

    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 1), min_df=2, sublinear_tf=True, max_features=20000)),
        ("clf", LogisticRegression(C=1, class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE)),
    ])
    model.fit(X_train, y_train)  # fitted on the training split only, like in the notebooks

    # Sanity check on the held-out test split (information only, nothing is tuned here)
    pred = model.predict(X_test)
    metrics = {
        "accuracy": round(accuracy_score(y_test, pred), 4),
        "precision": round(precision_score(y_test, pred), 4),
        "recall": round(recall_score(y_test, pred), 4),
        "f1": round(f1_score(y_test, pred), 4),
    }
    print("Test metrics:", metrics)

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"pipeline": model, "metrics": metrics, "sklearn_version": sklearn.__version__}, MODEL_PATH)
    print("Saved:", MODEL_PATH, "| scikit-learn", sklearn.__version__)


if __name__ == "__main__":
    main()
