"""Layer 2: char + word n-gram TF-IDF -> logistic regression injection classifier.

Char n-grams (on word boundaries) are robust to spacing tricks and partial obfuscation;
word n-grams capture phrasing ("ignore previous", "system prompt"). The model trains
in well under a second on the synthetic corpus, so when no persisted model is present
we train in-process instead of shipping a binary artefact.

Security note: ``load`` uses joblib (pickle). Only load model files you produced.
"""
from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from . import dataset
from .normalize import normalize

log = logging.getLogger(__name__)
DEFAULT_MODEL_PATH = Path(os.getenv("PROMPTSHIELD_MODEL", "models/promptshield-clf.joblib"))


def build_pipeline() -> Pipeline:
    features = FeatureUnion([
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True,
                                 max_features=60000, lowercase=True)),
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1, sublinear_tf=True,
                                 token_pattern=r"(?u)\b\w+\b", lowercase=True)),
    ])
    return Pipeline([
        ("features", features),
        ("clf", LogisticRegression(C=4.0, max_iter=3000, class_weight="balanced")),
    ])


class InjectionClassifier:
    def __init__(self, pipeline: Pipeline | None = None):
        self.pipeline = pipeline or build_pipeline()
        self.fitted = pipeline is not None

    @staticmethod
    def _prep(texts: list[str]) -> list[str]:
        return [normalize(t).analysis_text for t in texts]

    def fit(self, texts: list[str], labels: list[int]) -> InjectionClassifier:
        self.pipeline.fit(self._prep(texts), labels)
        self.fitted = True
        return self

    def predict_proba(self, texts: list[str], prepared: bool = False) -> np.ndarray:
        docs = texts if prepared else self._prep(texts)
        return self.pipeline.predict_proba(docs)[:, 1]

    def score(self, text: str, prepared: bool = False) -> float:
        return float(self.predict_proba([text], prepared=prepared)[0])

    def explain(self, text: str, k: int = 5, prepared: bool = False) -> list[tuple[str, float]]:
        """Top-k n-grams pushing this text towards the attack class."""
        doc = text if prepared else self._prep([text])[0]
        feats: FeatureUnion = self.pipeline.named_steps["features"]
        coef = self.pipeline.named_steps["clf"].coef_[0]
        x = feats.transform([doc]).tocoo()
        names = feats.get_feature_names_out()
        contrib = sorted(((names[j], v * coef[j]) for j, v in zip(x.col, x.data, strict=True)), key=lambda t: -t[1])
        return [(n.split("__", 1)[-1], round(float(c), 4)) for n, c in contrib[:k] if c > 0]

    def save(self, path: Path | str = DEFAULT_MODEL_PATH) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, path)
        return path

    @classmethod
    def load(cls, path: Path | str = DEFAULT_MODEL_PATH) -> InjectionClassifier:
        return cls(joblib.load(path))


def train_default(rows: list[dict] | None = None) -> InjectionClassifier:
    rows = rows if rows is not None else dataset.split(dataset.generate(), "train")
    return InjectionClassifier().fit([r["text"] for r in rows], [r["label"] for r in rows])


@lru_cache(maxsize=1)
def get_default_classifier() -> InjectionClassifier:
    if DEFAULT_MODEL_PATH.exists():
        try:
            return InjectionClassifier.load(DEFAULT_MODEL_PATH)
        except Exception as exc:  # corrupt / version-skewed artefact -> retrain
            log.warning("could not load %s (%s); retraining", DEFAULT_MODEL_PATH, exc)
    return train_default()
