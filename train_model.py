from pathlib import Path
import joblib, pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
P=Path(__file__).resolve().parent
d=load_breast_cancer(as_frame=True); X,y=d.data,d.target
a,b,c,e=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
m=Pipeline([("scaler",StandardScaler()),("classifier",LogisticRegression(max_iter=5000,random_state=42))]).fit(a,c)
z=m.predict(b); q=m.predict_proba(b)[:,1]
pd.DataFrame([{"accuracy":accuracy_score(e,z),"precision":precision_score(e,z),"recall":recall_score(e,z),"f1":f1_score(e,z),"roc_auc":roc_auc_score(e,q)}]).to_csv(P/"evaluation_metrics.csv",index=False)
joblib.dump(m,P/"model.joblib")
