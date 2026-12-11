# Driver Drowsiness Detection from EEG

Classifies a driver as **alert** or **drowsy** from brain activity (EEG) rather than camera footage.

## Results

Classical models on 270 engineered features, stratified 20% hold-out (405 samples, 203 alert / 202 drowsy):

| Model | Accuracy | Macro F1 |
|---|---|---|
| **XGBoost** | **86.2%** | **0.86** |
| Random forest | 84.0% | 0.84 |
| SVM (scaled) | 81.2% | 0.81 |
| Logistic regression | 68.1% | 0.66 |

A 1D CNN and a CNN+LSTM were also trained on the raw EEG windows; those runs are exploratory.

## Approach

1. **Input**: 30-channel EEG windows, each labelled alert (0) or drowsy (1), with a subject ID.
2. **Features**: per channel, five time-domain statistics plus four Welch band powers, giving 270 features per window (`data/EEG_features.csv`: 2,022 rows of `feat1`–`feat270`, `state`, `subject`).
3. **Models**: random forest, XGBoost, SVM and logistic regression on the features; 1D CNN and CNN+LSTM on the raw windows.
4. **Evaluation**: stratified 80/20 split, accuracy, precision, recall and F1 per class.

## Repository layout

```
data/EEG_features.csv                     engineered feature table
models/best_xgboost_model.pkl             trained XGBoost model
notebooks/EEG_Drowsiness_Analysis.ipynb   feature extraction, training and evaluation
reports/                                  project report (PDF)
```

## Running it

```bash
pip install -r requirements.txt
jupyter notebook notebooks/EEG_Drowsiness_Analysis.ipynb
```

The notebook was written in Google Colab and reads the raw dataset from `/content/EEG_drowsiness_dataset.csv`. The raw file is not committed (see `.gitignore`); place it there or change the path in the first cell. The feature table in `data/` lets you train the classical models without the raw data.

Using the saved model:

```python
import pickle, pandas as pd

model = pickle.load(open("models/best_xgboost_model.pkl", "rb"))
X = pd.read_csv("data/EEG_features.csv").drop(columns=["state", "subject"])
print(model.predict(X.head()))   # 0 = alert, 1 = drowsy
```

## Limitations

- The split is by window, not by subject, so windows from the same person can land in both train and test; a leave-subject-out split would give a stricter estimate.
- Results come from a single split without repeated runs.
