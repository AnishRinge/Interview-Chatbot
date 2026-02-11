import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
import joblib, os
import numpy as np

df = pd.read_csv("data/hr_answers.csv")
X_train, X_test, y_train, y_test = train_test_split(
    df["answer"], df["score"], test_size=0.2, random_state=42
)

reg = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1,2), min_df=1, max_features=20000)),
    ("ridge", Ridge(alpha=1.0))
])
reg.fit(X_train, y_train)
pred = np.clip(reg.predict(X_test), 0, 1)
print("HR R^2:", r2_score(y_test, pred))

os.makedirs("models", exist_ok=True)
joblib.dump(reg, "models/hr_score.joblib")
print("Saved -> models/hr_score.joblib")
