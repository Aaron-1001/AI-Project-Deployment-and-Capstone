from pathlib import Path
import joblib, numpy as np
from flask import Flask, request, jsonify
app=Flask(__name__)
model=joblib.load(Path(__file__).with_name("model.joblib"))
@app.get("/")
def home():
    return jsonify({"message":"Week 4 ML Prediction API","endpoints":["/health","/predict"]})
@app.get("/health")
def health():
    return jsonify({"status":"ok","model_loaded":True})
@app.post("/predict")
def predict():
    data=request.get_json(silent=True)
    if not isinstance(data,dict) or not isinstance(data.get("features"),list):
        return jsonify({"error":"Send JSON with a features array."}),400
    if len(data["features"]) != 30:
        return jsonify({"error":"features must contain exactly 30 numeric values."}),400
    try: x=np.asarray(data["features"],dtype=float)
    except (TypeError,ValueError): return jsonify({"error":"All features must be numeric."}),400
    if not np.isfinite(x).all(): return jsonify({"error":"Values must be finite."}),400
    pr=model.predict_proba(x.reshape(1,-1))[0]; label=int(model.predict(x.reshape(1,-1))[0])
    return jsonify({"prediction":label,"label":"benign" if label==1 else "malignant","probability_malignant":float(pr[0]),"probability_benign":float(pr[1]),"notice":"Educational demonstration only; not for medical diagnosis."})
if __name__=="__main__": app.run(host="127.0.0.1",port=5000)
