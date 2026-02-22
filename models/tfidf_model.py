import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from pathlib import Path


class TfidfLogistic:
    def __init__(self, max_features=20000, model_path=None):
        self.model_path = Path(model_path) if model_path else None
        self.le = LabelEncoder()
        self.pipe = Pipeline([
            ("tfidf", TfidfVectorizer(max_features=max_features, ngram_range=(1,2))),
            ("clf", LogisticRegression(max_iter=1000))
        ])

    def fit(self, texts, labels):
        y = self.le.fit_transform(labels)
        self.pipe.fit(texts, y)
        return self

    def predict(self, texts):
        preds = self.pipe.predict(texts)
        return self.le.inverse_transform(preds)

    def predict_proba(self, texts):
        return self.pipe.predict_proba(texts)

    def save(self, path=None):
        path = Path(path or self.model_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"pipe": self.pipe, "le": self.le}, path)

    @classmethod
    def load(cls, path):
        obj = joblib.load(path)
        inst = cls()
        inst.pipe = obj["pipe"]
        inst.le = obj["le"]
        inst.model_path = Path(path)
        return inst
