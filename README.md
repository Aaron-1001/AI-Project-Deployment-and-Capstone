# Week 4: AI Project Deployment & Capstone

End-to-end binary classification project using the Scikit-learn Breast Cancer Wisconsin dataset.

- Preprocessing: StandardScaler
- Model: Logistic Regression in a Scikit-learn Pipeline
- Evaluation: accuracy, precision, recall, F1-score, ROC-AUC and confusion matrix
- Serialization: Joblib (`model.joblib`)
- Deployment: Flask API (`/`, `/health`, `/predict`)
- Input validation: requires exactly 30 finite numeric features

## Run
```bash
python -m pip install -r requirements.txt
python train_model.py
python app.py
```
In another terminal, run `python test_api.py`. See `sample_request.json` for a sample payload.

The target encoding is 0=malignant and 1=benign. This is an educational software project only, not a medical diagnostic tool. For public deployment use a production WSGI server, HTTPS, access controls and monitoring; do not expose Flask's development server directly.
