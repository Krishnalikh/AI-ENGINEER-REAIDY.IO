import re
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

REGEX_PATTERNS = {
    "Name": r"^[A-Za-z ,.'-]{2,100}$",
    "Date of Birth": r"^(?:\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|\d{4}[-/]\d{1,2}[-/]\d{1,2})$",
    "Email": r"^[\w\.-]+@[\w\.-]+\.\w{2,}$",
    "Phone": r"^\+?[\d\-\s\(\)]{7,20}$",
    "Postal": r"^[A-Za-z0-9 \-]{3,10}$",
    "Address": r"^.{5,200}$",
    "City": r"^[A-Za-z \-]{2,100}$"
}

def _feature_engineer(value: str, conf: float):
    v = value or ""
    length = len(v)
    digits = sum(c.isdigit() for c in v)
    alphas = sum(c.isalpha() for c in v)
    punct = sum(1 for c in v if not c.isalnum() and not c.isspace())
    digit_ratio = digits / (length + 1e-6)
    alpha_ratio = alphas / (length + 1e-6)
    punct_ratio = punct / (length + 1e-6)
    return [length, digit_ratio, alpha_ratio, punct_ratio, float(conf) / 100.0]

class Validator:
    def __init__(self):
        self.models = {}
        self._train_models()

    def _train_models(self):
        for field, pat in REGEX_PATTERNS.items():
            pos = []
            neg = []
            for i in range(300):
                if field == "Email":
                    pos_val = f"user{i}@example.com"
                    neg_val = f"user{i}exampledotcom"
                elif field == "Phone":
                    pos_val = f"+1 (555) {100 + i:03d}-{2000 + i%100:04d}"
                    neg_val = f"phone{i}abc"
                elif field in ("Date of Birth",):
                    pos_val = f"{(i%28)+1:02d}/{(i%12)+1:02d}/{1980 + (i%30)}"
                    neg_val = f"{i}-{i}-{i}"
                elif field == "Name":
                    pos_val = f"Testname{i} Last{i}"
                    neg_val = f"{i}@@invalid"
                else:
                    pos_val = f"Sample {i} Street"
                    neg_val = "".join(["$" for _ in range((i%5)+1)])
                pos.append((_feature_engineer(pos_val, 90 + (i%10)), 1))
                neg.append((_feature_engineer(neg_val, 30 + (i%40)), 0))
            X = np.array([p for p, y in pos + neg])
            y = np.array([y for p, y in pos + neg])
            try:
                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
                clf = LogisticRegression(max_iter=500)
                clf.fit(X_train, y_train)
            except Exception:
                clf = None
            self.models[field] = clf

    def regex_validate(self, field: str, value: str) -> bool:
        if not value:
            return False
        pat = REGEX_PATTERNS.get(field)
        if not pat:
            return bool(value.strip())
        return re.match(pat, value.strip()) is not None

    def ml_score(self, field: str, value: str, confidence: float) -> float:
        model = self.models.get(field)
        feats = np.array(_feature_engineer(value or "", confidence)).reshape(1, -1)
        if model is None:
            return 1.0 if self.regex_validate(field, value) else 0.0
        try:
            proba = model.predict_proba(feats)[0, 1]
            return float(proba)
        except Exception:
            return 0.0