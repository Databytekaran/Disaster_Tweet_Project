# NLP Project for Disaster Tweet Classification

Classifies a tweet as **Disaster (1)** or **Non-Disaster (0)** using TF-IDF features and Logistic Regression, with a small Flask web app.

## Project structure

```
.
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_preparation.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_model_training.ipynb
│   └── 05_model_evaluation.ipynb
├── data/twitter_disaster.csv      # dataset (7,613 tweets)
├── src/preprocessing.py           # text cleaning + split (same code as Notebook 2)
├── train_model.py                 # trains and saves the model
├── model/disaster_model.joblib    # saved model (created by train_model.py)
├── app.py                         # Flask backend
├── templates/index.html           # frontend
├── static/style.css               # styling
├── requirements.txt
└── Procfile                       # for deployment (gunicorn)
```

## Setup (Python 3.11)

```bash
python -m venv venv
venv\Scripts\activate            # Windows   (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
python train_model.py            # recreates model/disaster_model.joblib
python app.py                    # open http://127.0.0.1:5000
```

Run `python train_model.py` on your own computer so the saved model matches your scikit-learn version. A model saved with a different scikit-learn version may fail to load or show warnings.

## Notebooks

Run them in order, 01 to 05 (**Kernel -> Restart & Run All**). Each notebook repeats the earlier preparation code so it also works on its own. The notebooks look for the CSV in the project folder, `data/`, or `../data/`.

## API

`POST /predict` with JSON `{"tweet": "..."}` (max 500 characters):

```json
{"label": 1, "prediction": "Disaster", "confidence": 82.7, "disaster_probability": 82.7}
```

Errors return HTTP 400 with `{"error": "..."}`. `GET /health` returns `{"status": "ok"}`.

## Results (held-out test set, 1,352 tweets)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Linear SVM (evaluated in Notebook 5) | 0.7848 | 0.7385 | 0.7291 | 0.7338 |
| Logistic Regression (used by the web app) | 0.7833 | 0.7366 | 0.7273 | 0.7319 |

Both models tied in 5-fold cross-validation on the training data (F1 0.7367 vs 0.7360). Logistic Regression was chosen for the web app because it gives probabilities, which are shown as a confidence value. Its test score was computed once by `train_model.py` for reporting, not for choosing the model.

## Limitations

- TF-IDF counts words, so the model does not truly understand context. In a quick check with hand-written tweets, "This movie was a disaster." and "I love watching earthquake documentaries." were both predicted as Disaster, although they are not. The confidence shown is the model's probability, not a guarantee.
- Some strong features are names of events in this dataset (for example hiroshima), so tweets about new events may score lower.
- Some labels in the dataset look ambiguous, which limits the achievable score.
- Test F1 has an uncertainty of roughly +/- 0.03.
- The app runs a single model on English tweets and has no authentication or rate limiting. It is meant for demonstration.

## Deployment

The `Procfile` runs the app with gunicorn (`gunicorn app:app`), which works on platforms such as Render or Railway. Set the start command to the same line, install `requirements.txt`, and run `python train_model.py` during the build step (or commit `model/disaster_model.joblib` built with the same scikit-learn version).
