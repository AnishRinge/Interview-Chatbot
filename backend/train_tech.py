import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
import joblib, os

df = pd.read_csv("data/tech_answers.csv")
X_train, X_test, y_train, y_test = train_test_split(
    df["answer"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
)

clf = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1,2), min_df=1, max_features=20000)),
    ("lr", LogisticRegression(max_iter=1000))
])
clf.fit(X_train, y_train)
pred = clf.predict(X_test)
print("TECH F1:", f1_score(y_test, pred))

os.makedirs("models", exist_ok=True)
joblib.dump(clf, "models/tech_quality.joblib")
print("Saved -> models/tech_quality.joblib")
